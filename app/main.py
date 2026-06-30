# app/main.py
import os
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from app.model_loader import Autoencoder, CellClassifier, LABEL_MAPPING

app = FastAPI(
    title="Immune Cell scRNA-seq Production Pipeline",
    description="Production API serving a deep learning pipeline via latent manifold spaces.",
    version="1.0.0"
)

# Global model placeholders
autoencoder = Autoencoder(input_dim=765, latent_dim=32)
classifier = CellClassifier(input_dim=32, num_classes=10)

@app.on_event("startup")
def load_model_artifacts():
    """Initializes models and loads serialized weights securely on startup."""
    ae_path = "models/autoencoder.pt"
    clf_path = "models/classifier.pt"
    
    if os.path.exists(ae_path) and os.path.exists(clf_path):
        try:
            autoencoder.load_state_dict(torch.load(ae_path, map_location=torch.device('cpu')))
            classifier.load_state_dict(torch.load(clf_path, map_location=torch.device('cpu')))
            print("Successfully loaded production weights from disk.")
        except Exception as e:
            print(f"Error reading model artifacts: {e}. Starting with raw weights.")
    else:
        print("Model state files not found. Initializing server with default baseline weights.")
        
    autoencoder.eval()
    classifier.eval()

class CellExpressionInput(BaseModel):
    # Enforces exact scRNA-seq feature dimensions via array constraints
    expressions: List[float] = Field(..., min_items=765, max_items=765, example=[0.0] * 765)

class PredictionOutput(BaseModel):
    cell_type: str
    confidence: float
    latent_space_vector: List[float]

@app.get("/health", status_code=200)
def health_check():
    """Liveness probe for orchestration and container health checks."""
    return {"status": "healthy", "service": "scRNA-seq classifier ready"}

@app.post("/predict", response_model=PredictionOutput)
def predict_cell_type(payload: CellExpressionInput):
    """Processes log expression matrices and outputs classification probabilities."""
    try:
        # Convert incoming matrix array into a PyTorch evaluation tensor [1, 765]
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
            cell_type=LABEL_MAPPING.get(class_id, "Unknown Subtype"),
            confidence=float(confidence.item()),
            latent_space_vector=latent_vector.squeeze(0).tolist()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Engine Exception: {str(e)}")