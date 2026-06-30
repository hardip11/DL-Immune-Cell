"""
scripts/fetch_data.py

Regenerates data/processed_counts.csv and data/labels.csv from their
public source: scanpy's built-in pbmc68k_reduced() dataset, itself
derived from 10x Genomics' public PBMC 68k dataset.

This exists so the repo is reproducible without committing the raw CSVs
to git and without needing a DVC remote. The data is small (under 4MB)
and free to regenerate, so this is the right call for a portfolio
project, in a production setting with multi-GB matrices, this would
instead be a `dvc pull` from an S3 or GCS remote.

Usage:
    pip install scanpy
    python scripts/fetch_data.py
"""
import os
import scanpy as sc


def fetch_and_save(output_dir: str = "data"):
    os.makedirs(output_dir, exist_ok=True)

    print("Downloading pbmc68k_reduced() from scanpy's public dataset registry...")
    adata = sc.datasets.pbmc68k_reduced()
    print(f"Loaded {adata.n_obs} cells x {adata.n_vars} genes.")

    # X is the processed (already filtered/normalized) expression matrix.
    # This matches what train_pipeline.py expects: rows are cells
    # (indexed by barcode), columns are gene symbols.
    counts_path = os.path.join(output_dir, "processed_counts.csv")
    adata.to_df().to_csv(counts_path)
    print(f"Saved {counts_path}")

    # bulk_labels is the cell-type annotation scanpy ships with this
    # dataset. This is the column train_pipeline.py reads to build the
    # classifier's label set.
    labels_path = os.path.join(output_dir, "labels.csv")
    adata.obs[["bulk_labels"]].to_csv(labels_path)
    print(f"Saved {labels_path}")


if __name__ == "__main__":
    fetch_and_save()
