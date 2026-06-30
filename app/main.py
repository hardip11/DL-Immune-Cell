# app/main.py
import os
import json
import torch
import mlflow.pytorch
import mlflow.artifacts
from mlflow import MlflowClient
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from app.model_loader import REGISTERED_AUTOENCODER_NAME, REGISTERED_CLASSIFIER_NAME, CHAMPION_ALIAS

# Everything the request handlers need (the two models, the label mapping,
# the expected input size) lives in this one dict for the life of the
# running process. It starts empty/unloaded. The lifespan function below
# fills it in at startup by asking the MLflow registry for whichever
# version is currently aliased "champion", rather than reading a fixed
# file path. Promoting a new model now just means moving the alias,
# this service does not need to know a version number even exists.
model_state = {"loaded": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- startup ----
    try:
        client = MlflowClient()

        # mlflow.pytorch.load_model reconstructs the full nn.Module
        # (architecture and weights together) from whatever run is
        # behind the "champion" alias right now.
        autoencoder = mlflow.pytorch.load_model(f"models:/{REGISTERED_AUTOENCODER_NAME}@{CHAMPION_ALIAS}")
        classifier = mlflow.pytorch.load_model(f"models:/{REGISTERED_CLASSIFIER_NAME}@{CHAMPION_ALIAS}")
        autoencoder.eval()
        classifier.eval()

        # The label mapping and dimensions aren't part of the pytorch
        # model object, they were logged as a separate file artifact on
        # the same run. We find that run via the champion alias, then
        # pull the config file that run produced.
        champion_version = client.get_model_version_by_alias(REGISTERED_CLASSIFIER_NAME, CHAMPION_ALIAS)
        config_path = mlflow.artifacts.download_artifacts(
            run_id=champion_version.run_id, artifact_path="model_config.json"
        )
        with open(config_path) as f:
            config = json.load(f)
        label_mapping = {int(k): v for k, v in config["label_mapping"].items()}

        model_state["autoencoder"] = autoencoder
        model_state["classifier"] = classifier
        model_state["input_dim"] = config["input_dim"]
        model_state["label_mapping"] = label_mapping
        model_state["champion_version"] = champion_version.version
        model_state["loaded"] = True
        print(f"Loaded champion classifier v{champion_version.version} from the MLflow registry "
              f"({config['num_classes']} classes, input_dim={config['input_dim']}).")
    except Exception as e:
        # Model state stays unloaded. The API still starts (so /health
        # is reachable for debugging), but /predict will return a clear
        # 503 instead of crashing or silently serving garbage.
        print(f"Error loading champion model from registry: {e}. /predict will be unavailable until this is fixed.")

    yield
    # ---- shutdown ----
    model_state.clear()
    model_state["loaded"] = False


app = FastAPI(
    title="Immune Cell scRNA-seq Production Pipeline",
    description="Production API serving a deep learning pipeline via latent manifold spaces.",
    version="1.0.0",
    lifespan=lifespan
)


class CellExpressionInput(BaseModel):
    # Enforces exact scRNA-seq feature dimensions via array constraints
    expressions: List[float] = Field(..., min_length=765, max_length=765, examples=[[0.0] * 765])


class PredictionOutput(BaseModel):
    cell_type: str
    confidence: float
    latent_space_vector: List[float]


@app.get("/health", status_code=200)
def health_check():
    """
    Reports actual model readiness, not just process liveness, and which
    registry version is currently being served. An orchestrator (or a
    person curling this) can tell the difference between "the server is
    up" and "the server is up but has no champion model to serve."
    """
    if model_state.get("loaded"):
        return {
            "status": "healthy",
            "model_loaded": True,
            "champion_version": model_state.get("champion_version")
        }
    return {
        "status": "degraded",
        "model_loaded": False,
        "detail": "No champion model loaded from the registry. /predict will return 503."
    }


@app.post("/predict", response_model=PredictionOutput)
def predict_cell_type(payload: CellExpressionInput):
    """Processes log expression matrices and outputs classification probabilities."""
    if not model_state.get("loaded"):
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model, promote it to champion, and restart the service."
        )

    try:
        autoencoder = model_state["autoencoder"]
        classifier = model_state["classifier"]
        label_mapping = model_state["label_mapping"]

        # Convert incoming matrix array into a PyTorch evaluation tensor [1, input_dim]
        input_tensor = torch.tensor([payload.expressions], dtype=torch.float32)

        with torch.no_grad():
            # Extract latent representations
            latent_vector = autoencoder.encoder(input_tensor)

            # Predict raw logits and convert to confidence distribution
            logits = classifier(latent_vector)
            probabilities = torch.softmax(logits, dim=1)

            confidence, predicted_idx = torch.max(probabilities, dim=1)

        class_id = int(predicted_idx.item())
        return PredictionOutput(
            cell_type=label_mapping.get(class_id, "Unknown Subtype"),
            confidence=float(confidence.item()),
            latent_space_vector=latent_vector.squeeze(0).tolist()
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Engine Exception: {str(e)}")

