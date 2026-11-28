"""Global configuration, robot definitions, and reproducibility helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(os.environ.get("DATASET_PATH", PROJECT_ROOT / "Datasets"))
OUTPUT_PATH = Path(os.environ.get("OUTPUT_PATH", PROJECT_ROOT / "Output"))
FIXED_SEED = 42

ROBOT_CONFIGS = {
    "Reacher3": {
        "input_cols": ["x", "y", "q1", "q2", "q3", "dx", "dy"],
        "target_cols": ["dq1", "dq2", "dq3"],
        "dims": 2,
    },
    "Reacher4": {
        "input_cols": ["x", "y", "z", "q1", "q2", "q3", "q4", "dx", "dy", "dz"],
        "target_cols": ["dq1", "dq2", "dq3", "dq4"],
        "dims": 3,
    },
    "Reacher6": {
        "input_cols": [
            "x", "y", "z",
            "q1", "q2", "q3", "q4", "q5", "q6",
            "dx", "dy", "dz",
        ],
        "target_cols": ["dq1", "dq2", "dq3", "dq4", "dq5", "dq6"],
        "dims": 3,
    },
}


def set_seeds(seed: int = FIXED_SEED) -> None:
    """Set random seeds for Python, NumPy, and TensorFlow reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
