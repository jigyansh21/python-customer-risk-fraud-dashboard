"""Fetch and store the Kaggle Credit Risk Dataset locally via kagglehub."""
from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

TARGET_PATH = Path(__file__).resolve().parent / "data" / "credit_risk_dataset.csv"


def fetch_kaggle_dataset(target_path: Path = TARGET_PATH) -> Path:
    """Download `laotse/credit-risk-dataset` and copy its CSV into data/."""
    dataset_dir = Path(kagglehub.dataset_download("laotse/credit-risk-dataset"))
    csv_files = list(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in downloaded directory: {dataset_dir}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_files[0], target_path)
    return target_path


if __name__ == "__main__":
    saved_path = fetch_kaggle_dataset()
    print(f"Dataset saved to {saved_path}")
