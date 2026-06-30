# app/model_loader.py
import json
import torch
import torch.nn as nn
from typing import Dict

# Shared names for the MLflow Model Registry. Both train_pipeline.py
# (which registers new versions) and main.py (which serves whichever
# version is currently aliased "champion") import these from here, so
# the names can never drift apart between training and serving.
REGISTERED_AUTOENCODER_NAME = "immune-cell-autoencoder"
REGISTERED_CLASSIFIER_NAME = "immune-cell-classifier"
CHAMPION_ALIAS = "champion"

class Autoencoder(nn.Module):
    """
    Multi-layer Autoencoder for capturing non-linear biological manifolds 
    in single-cell RNA-seq token profiles.
    """
    def __init__(self, input_dim: int = 765, latent_dim: int = 32):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def forward(self, x: torch.Tensor):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

class CellClassifier(nn.Module):
    """
    Downstream Feed-Forward Neural Network that classifies immune cell subsets 
    directly from the Autoencoder's low-dimensional latent space.
    """
    def __init__(self, input_dim: int = 32, num_classes: int = 10):
        super(CellClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

# This is the fix for the label mismatch bug from earlier. There is no
# hardcoded LABEL_MAPPING here anymore. The label order that LabelEncoder
# assigns depends on the alphabetical sort of whatever strings are in
# THIS run's labels.csv, so the only correct source for that order is
# the config file train_pipeline.py saves right next to the weights.
def load_model_config(config_path: str) -> dict:
    """
    Loads the model_config.json artifact that train_pipeline.py writes
    after training. Contains num_classes, input_dim, latent_dim, and
    the label_mapping (index -> cell type name) taken directly from
    encoder.classes_, so it always matches the weights it ships with.
    """
    with open(config_path, "r") as f:
        config = json.load(f)
    # JSON object keys are always strings, even if they started as ints,
    # so we convert them back since predicted_idx.item() gives us an int.
    config["label_mapping"] = {
        int(idx): name for idx, name in config["label_mapping"].items()
    }
    return config