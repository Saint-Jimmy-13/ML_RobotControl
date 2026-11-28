"""Data loading and standardization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DATASET_PATH


def get_dataset_files(
    robot_name: str,
    dataset_version: str = "v1",
    dataset_dir: Path = DATASET_PATH,
) -> Tuple[Path, Path]:
    """Return (train_csv, test_csv) paths for a given robot and dataset version."""
    if dataset_version not in ("v1", "v2"):
        raise ValueError(f"Unsupported dataset_version '{dataset_version}'; expected 'v1' or 'v2'.")
    version_suffix = "1" if dataset_version == "v1" else "2"
    prefix = robot_name.lower()
    return (
        Path(dataset_dir) / f"{prefix}_train_{version_suffix}.csv",
        Path(dataset_dir) / f"{prefix}_test_{version_suffix}.csv",
    )


def load_data(
    files: Iterable[Path],
    input_cols: list[str],
    target_cols: list[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and concatenate CSV files into feature and target NumPy arrays."""
    dfs = []
    files = list(files)
    for f in files:
        path = Path(f)
        if not path.exists():
            print(f"[WARNING] File not found: {path}")
            continue
        dfs.append(pd.read_csv(path, sep=",", header=0))

    if not dfs:
        raise FileNotFoundError(f"No valid dataset files found in {[str(f) for f in files]}")

    data = pd.concat(dfs, ignore_index=True)
    print(f"Loaded data shape: {data.shape}")
    return data[input_cols].values, data[target_cols].values


def preprocess_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
):
    """Standardize inputs and outputs, fitting scalers only on the training split."""
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train_s = scaler_x.fit_transform(X_train)
    y_train_s = scaler_y.fit_transform(y_train)

    X_test_s = scaler_x.transform(X_test)
    y_test_s = scaler_y.transform(y_test)

    return X_train_s, y_train_s, X_test_s, y_test_s, scaler_x, scaler_y
