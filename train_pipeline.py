# train_pipeline.py
import os
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, classification_report
import mlflow
import mlflow.pytorch
from mlflow import MlflowClient
from app.model_loader import Autoencoder, CellClassifier, REGISTERED_AUTOENCODER_NAME, REGISTERED_CLASSIFIER_NAME, CHAMPION_ALIAS

def run_training_pipeline():
    print("Initializing Data Ingestion Pipeline...")
    
    # Assert data existence dynamically
    counts_path = "data/processed_counts.csv"
    labels_path = "data/labels.csv"
    
    if not os.path.exists(counts_path) or not os.path.exists(labels_path):
        raise FileNotFoundError("Missing local source csv files inside /data directory.")
        
    # Read true CSV matrices
    X_df = pd.read_csv(counts_path, index_col=0)
    y_df = pd.read_csv(labels_path, index_col=0)
    
    # Align rows perfectly
    y_df = y_df.loc[X_df.index]
    
    # Convert text designations to structural class integers
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_df['bulk_labels'])
    num_classes = len(np.unique(y_encoded))
    
    # Stratified split to maintain rare variant cell distributions
    X_train, X_test, y_train, y_test = train_test_split(
        X_df.values, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )
    
    # Transition arrays cleanly into tensor variables
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    # MLflow Tracking configurations
    mlflow.set_experiment("scRNA-Seq_Immune_Classification")
    
    hyperparams = {
        "learning_rate": 0.001,
        "epochs": 15,
        "batch_size": 64,
        "latent_dimension": 32,
        "l1_sparsity_coefficient": 1e-5
    }
    
    with mlflow.start_run() as run:
        mlflow.log_params(hyperparams)
        print(f"Tracking run under MLflow context ID: {run.info.run_id}")
        
        # Instantiate model frames using common config properties
        ae = Autoencoder(input_dim=X_train.shape[1], latent_dim=hyperparams["latent_dimension"])
        clf = CellClassifier(input_dim=hyperparams["latent_dimension"], num_classes=num_classes)
        
        criterion_ae = nn.MSELoss()
        criterion_clf = nn.CrossEntropyLoss()
        optimizer = optim.Adam(list(ae.parameters()) + list(clf.parameters()), lr=hyperparams["learning_rate"])
        
        # Training batches loop execution
        print("Commencing network optimization loops...")
        dataset_size = X_train_t.shape[0]
        
        for epoch in range(hyperparams["epochs"]):
            ae.train()
            clf.train()
            
            # Simple, clear batching iteration
            permutation = torch.randperm(dataset_size)
            epoch_loss = 0.0
            
            for i in range(0, dataset_size, hyperparams["batch_size"]):
                indices = permutation[i:i+hyperparams["batch_size"]]
                batch_x, batch_y = X_train_t[indices], y_train_t[indices]
                
                optimizer.zero_grad()
                reconstructed, latent = ae(batch_x)
                outputs = clf(latent)
                
                # Structural calculations
                loss_ae = criterion_ae(reconstructed, batch_x)
                loss_clf = criterion_clf(outputs, batch_y)
                
                # L1 penalty on the encoder weights encourages sparser,
                # more interpretable latent features
                l1_penalty = sum(torch.norm(param, 1) for param in ae.encoder.parameters())
                
                total_loss = loss_ae + loss_clf + (hyperparams["l1_sparsity_coefficient"] * l1_penalty)
                total_loss.backward()
                optimizer.step()
                
                epoch_loss += total_loss.item()
                
            # Log structured metrics per epoch interval
            mlflow.log_metric("epoch_aggregate_loss", epoch_loss / (dataset_size / hyperparams["batch_size"]), step=epoch)
            print(f"Completed Epoch {epoch+1}/{hyperparams['epochs']} | Loss: {epoch_loss:.4f}")
            
        # Evaluation Validation Phase
        ae.eval()
        clf.eval()
        with torch.no_grad():
            _, test_latent = ae(X_test_t)
            test_outputs = clf(test_latent)
            predictions = torch.argmax(test_outputs, dim=1)
            
            # Compute evaluation accuracy metrics
            correct = (predictions == y_test_t).sum().item()
            accuracy = correct / y_test_t.size(0)

            # Macro F1 weighs every class equally regardless of how many
            # samples it has, which matters a lot here since the smallest
            # class (CD4+/CD45RA+/CD25- Naive T) has only 8 samples total.
            macro_f1 = f1_score(y_test_t.numpy(), predictions.numpy(), average="macro")

        print(f"Pipeline complete. Achieved Out-of-Sample Accuracy: {accuracy * 100:.2f}%")
        print(f"Macro F1: {macro_f1:.4f}")
        print("\nPer-class report:")
        print(classification_report(
            y_test_t.numpy(), predictions.numpy(),
            target_names=list(encoder.classes_), zero_division=0
        ))

        mlflow.log_metric("final_test_accuracy", accuracy)
        mlflow.log_metric("final_test_macro_f1", macro_f1)
        
        # Ensure target structures exist and save files securely
        os.makedirs("models", exist_ok=True)
        torch.save(ae.state_dict(), "models/autoencoder.pt")
        torch.save(clf.state_dict(), "models/classifier.pt")

        # This is the fix for the label mismatch bug: encoder.classes_ is
        # the REAL index-to-name mapping that LabelEncoder produced for
        # this specific dataset (sorted alphabetically). We save it here
        # instead of relying on someone hand-typing a dict that has to
        # stay in sync by luck. main.py will read this file at startup
        # instead of guessing.
        model_config = {
            "num_classes": num_classes,
            "input_dim": int(X_train.shape[1]),
            "latent_dim": hyperparams["latent_dimension"],
            "label_mapping": {int(i): label for i, label in enumerate(encoder.classes_)}
        }
        with open("models/model_config.json", "w") as f:
            json.dump(model_config, f, indent=2)
        print("Saved models/model_config.json (label mapping + dimensions).")

        # Register both models as new versions under their registered
        # names. Passing registered_model_name here does two things in
        # one call: logs the model as a run artifact (same as before)
        # AND creates a new version under that name in the registry.
        ae_model_info = mlflow.pytorch.log_model(
            ae, "autoencoder_state", registered_model_name=REGISTERED_AUTOENCODER_NAME
        )
        clf_model_info = mlflow.pytorch.log_model(
            clf, "classifier_state", registered_model_name=REGISTERED_CLASSIFIER_NAME
        )
        mlflow.log_artifact("models/model_config.json")
        print(f"Registered autoencoder v{ae_model_info.registered_model_version} "
              f"and classifier v{clf_model_info.registered_model_version}.")

        # This is the actual point of versioning: a new version existing
        # is not the same as a new version being SERVED. We only move the
        # "champion" alias onto this run's classifier if it beats whatever
        # is currently champion on macro F1. If nothing is aliased yet
        # (first run ever), this version becomes champion by default.
        client = MlflowClient()
        promote = True
        try:
            current_champion = client.get_model_version_by_alias(REGISTERED_CLASSIFIER_NAME, CHAMPION_ALIAS)
            champion_run = client.get_run(current_champion.run_id)
            champion_macro_f1 = champion_run.data.metrics.get("final_test_macro_f1", 0.0)
            if macro_f1 <= champion_macro_f1:
                promote = False
                print(f"New classifier (macro F1={macro_f1:.4f}) did not beat the current "
                      f"champion (v{current_champion.version}, macro F1={champion_macro_f1:.4f}). "
                      f"Leaving champion alias untouched.")
        except Exception:
            # No version has the "champion" alias yet, so this is the
            # first registered version, nothing to compare against.
            print("No existing champion found. This will become the first champion.")

        if promote:
            client.set_registered_model_alias(
                REGISTERED_CLASSIFIER_NAME, CHAMPION_ALIAS, clf_model_info.registered_model_version
            )
            client.set_registered_model_alias(
                REGISTERED_AUTOENCODER_NAME, CHAMPION_ALIAS, ae_model_info.registered_model_version
            )
            print(f"Promoted classifier v{clf_model_info.registered_model_version} and "
                  f"autoencoder v{ae_model_info.registered_model_version} to '{CHAMPION_ALIAS}'.")

if __name__ == "__main__":
    run_training_pipeline()