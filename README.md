# Production-Grade Single-Cell RNA-seq (scRNA-seq) Immune Cell Classifier

An end-to-end MLOps pipeline that tracks, versions, and serves a deep learning system for immune cell subset classification from transcriptomic profiles.

## Project Overview & Scientific Context

Peripheral Blood Mononuclear Cells (PBMCs) form a critical pillar of the human immune system, consisting of diverse functional subsets (T cells, B cells, Natural Killer cells, Dendritic cells, and others). Identifying these subsets from gene expression data is a common step in immune profiling and vaccine response research.

This repository wraps a small deep learning workflow in production-style infrastructure. A **PyTorch Autoencoder** compresses high-dimensional gene expression data into a lower-dimensional latent space. A downstream **Feed-Forward Classifier** then predicts the immune cell subset directly from that latent space.

---

## The MLOps Stack

| Component | Technology | What it actually does in this repo |
| :--- | :--- | :--- |
| **Inference Layer** | `FastAPI` + `Uvicorn` | Serves `/health` and `/predict`. Loads the model at startup using FastAPI's `lifespan` handler, not the older `on_event` pattern. |
| **Experiment Tracking** | `MLflow` | Logs hyperparameters, per-epoch loss, final test accuracy, and macro F1 for every training run. |
| **Model Registry** | `MLflow Model Registry` | Every training run registers a new versioned model. A version is only promoted to the `champion` alias if it beats the current champion's macro F1. The API always serves whatever is currently aliased `champion`, it has no hardcoded version number or file path. |
| **Data Versioning** | `DVC` | `data/processed_counts.csv` and `data/labels.csv` are tracked as small `.dvc` pointer files instead of being committed directly to git. No remote storage is configured, the dataset is small (under 4MB) and public, so a cloud remote wasn't worth setting up for this project. See "Data" below. |
| **Containerization** | `Docker` | Packages the FastAPI service together with the local MLflow registry (`mlruns/`), so the container can load the `champion` model without needing a separately hosted MLflow server. Built with a non-root user and a `/health`-based `HEALTHCHECK`. |

---

## Model Versioning

This is the part of the stack that does the most work, so it's worth describing on its own.

`train_pipeline.py` does three things every time it runs:
1. Trains the autoencoder and classifier, logs metrics to MLflow.
2. Registers a new version of both models under fixed registry names (`immune-cell-autoencoder`, `immune-cell-classifier`).
3. Compares the new run's macro F1 against whatever is currently aliased `champion`. Only promotes the new version if it's actually better. The very first run becomes champion by default, since there's nothing to compare against yet.

`app/main.py` never reads a local `.pt` file. At startup it asks the registry "what's currently `champion`" and loads exactly that, along with the label mapping and input dimensions that were saved alongside it during training. Promoting a new model going forward is just moving an alias, no redeploying weight files, no touching the API code.

---

## Data

The dataset is `scanpy`'s public `pbmc68k_reduced()` set (700 cells, 765 genes, 10 immune lineage labels), itself derived from 10x Genomics' public PBMC 68k dataset.

To regenerate it from source instead of relying on the committed `.dvc` pointers:
```
pip install scanpy
python scripts/fetch_data.py
```

This is also why no DVC remote is configured: the data is small, public, and free to regenerate from a documented source. In a setting with multi-GB matrices that aren't publicly reproducible, this would instead push to an S3 or GCS remote.

---

## Repository Structure

```text
DL-Immune-Cell/
├── app/
│   ├── __init__.py
│   ├── main.py                      # FastAPI app: /health, /predict, registry-based model loading
│   └── model_loader.py              # Model architectures + registry name constants
├── data/
│   ├── processed_counts.csv.dvc     # DVC pointer (real file lives in local DVC cache)
│   ├── labels.csv.dvc               # DVC pointer
│   └── .gitignore                   # Keeps the real CSVs out of git
├── scripts/
│   └── fetch_data.py                # Regenerates the dataset from its public source
├── train_pipeline.py                # Training, MLflow logging, registry promotion
├── Dockerfile                       # Packages the API + local MLflow registry
├── .dockerignore
├── requirements.txt
├── .dvc/                            # DVC config (no remote configured)
├── .dvcignore
└── .gitignore
```

`models/` and `mlruns/` exist locally once you run `train_pipeline.py`, but are gitignored. Model versioning is handled by the MLflow registry, not by committing weight files to git.

---

## Running it locally

```
pip install -r requirements.txt
python train_pipeline.py
uvicorn app.main:app --reload
curl http://localhost:8000/health
```

## Running it with Docker

`train_pipeline.py` must be run locally at least once before building the image, the build copies the local `mlruns/` registry into the container, so it needs to exist first.

```
python train_pipeline.py
docker build -t immune-cell-classifier .
docker run -p 8000:8000 immune-cell-classifier
curl http://localhost:8000/health
```

---

## Known Gaps

Being upfront about real limitations in the current model:

- **Class imbalance.** Two of the ten immune lineages have under 15 total samples, which drags down macro F1 even though overall accuracy is solid. Worth addressing with stratified k-fold cross-validation or merging the rarest classes.
- **No random seed set** for model weight initialization or batch shuffling, so re-running training produces slightly different accuracy and macro F1 each time.
