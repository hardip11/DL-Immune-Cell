# app/model_loader.py
import torch
import torch.nn as nn
from typing import Dict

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

# Strongly typed mapping dictionary for inference payloads
LABEL_MAPPING: Dict[int, str] = {
    0: "CD14+ Monocyte", 
    1: "Dendritic", 
    2: "CD56+ NK", 
    3: "CD4+/CD25 T Reg", 
    4: "CD19+ B", 
    5: "CD8+ Cytotoxic T",
    6: "CD4+/CD45RO+ Memory", 
    7: "CD8+/CD45RA+ Naive Cytotoxic",
    8: "CD34+", 
    9: "CD4+/CD45RA+/CD25- Naive T"
}