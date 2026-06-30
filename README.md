# Production-Grade Single-Cell RNA-seq (scRNA-seq) Immune Cell Classifier

An end-to-end MLOps pipeline that tracks, versions, containerizes, and serves a deep learning system for immune cell subset classification from transcriptomic profiles.



## 🧬 Project Overview & Scientific Context

Peripheral Blood Mononuclear Cells (PBMCs) form a critical pillar of the human immune system, consisting of diverse functional subsets (e.g., T Cells, B Cells, Natural Killer Cells, and Dendritic Cells). In clinical settings, identifying transcriptional shifts within these subsets is vital for disease profiling and vaccine response validation. 

This repository scales a laboratory workflow into a production-grade asset. The underlying architecture leverages a **Multi-Layer PyTorch Autoencoder** to overcome the high dimensionality and inherent noise of raw transcriptomic matrices, projecting cells into a non-linear biological manifold. A downstream **Feed-Forward Classifier** is then layered directly over this optimized latent space to achieve highly accurate, fine-grained immune subset predictions.

---

## 🛠️ The MLOps Production Stack

To bridge the gap between academic exploration and resilient software engineering, this system wraps the deep learning models inside an institutional-grade infrastructure:

| Component | Technology | Purpose in This Repository |
| :--- | :--- | :--- |
| **Inference Layer** | `FastAPI` + `Uvicorn` | Exposes a lightweight RESTful API with automated input array dimension verification (`Pydantic`) and low-latency inference routing. |
| **Experiment Tracking** | `MLflow` | Automatically logs model hyperparameters, architectural states, loss optimization metrics, and final model binaries per training iteration. |
| **Data Versioning** | `DVC` | Implements data lineage by creating lightweight pointer metadata files for large biological matrices (`processed_counts.csv`), protecting the core Git history from binary bloat. |
| **Containerization** | `Docker` | Packages the exact Python environment, package binaries, structural paths, and model states into an immutable, portable distribution image. |
| **Automation CI/CD** | `GitHub Actions` | Integrates pre-merge pipeline validation, enforcing automated integration tests, syntax checks, and server liveness checks. |

---

## 📂 Repository File Structure

```text
immune-cell-ops/
├── .github/
│   └── workflows/
│       └── ci.yaml               # GitHub Actions CI automation workflow
├── app/
│   ├── __init__.py
│   ├── main.py                   # FastAPI application router & endpoints
│   └── model_loader.py           # Shared, decoupled PyTorch structural models
├── data/
│   ├── processed_counts.csv.dvc  # DVC tracking pointer for the gene count matrix
│   └── labels.csv.dvc            # DVC tracking pointer for cell classification labels
├── models/
│   ├── autoencoder.pt            # Serialized encoder/decoder weights
│   └── classifier.pt             # Serialized classification weights
├── train_pipeline.py             # End-to-end data ingestion, L1 training & MLflow logging
├── Dockerfile                    # Multi-layer slim deployment production container configuration
└── requirements.txt              # Pinned micro-dependencies