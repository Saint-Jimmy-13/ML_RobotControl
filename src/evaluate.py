"""Evaluate pre-trained Neural Network models and scalers on test datasets."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

from src.config import DATASET_PATH, OUTPUT_PATH, ROBOT_CONFIGS
from src.data import get_dataset_files, load_data


def predict_joint_displacement(
    model,
    scaler_x,
    scaler_y,
    X_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict standardized and physical-unit joint displacements dq from raw inputs."""
    X_scaled = scaler_x.transform(X_raw)
    y_pred_scaled = model.predict(X_scaled, verbose=0)
    y_pred_raw = scaler_y.inverse_transform(y_pred_scaled)
    return y_pred_scaled, y_pred_raw


def evaluate_saved_models(
    robots: list[str],
    versions: list[str],
    dataset_dir: Path = DATASET_PATH,
    output_dir: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """Load saved .h5 models and .pkl scalers and evaluate them on test CSVs."""
    import tensorflow as tf

    rows = []
    for robot in robots:
        cfg = ROBOT_CONFIGS[robot]
        for version in versions:
            model_path = Path(output_dir) / f"best_model_{robot}_{version}.h5"
            scaler_x_path = Path(output_dir) / f"scaler_x_{robot}_{version}.pkl"
            scaler_y_path = Path(output_dir) / f"scaler_y_{robot}_{version}.pkl"

            for artifact in (model_path, scaler_x_path, scaler_y_path):
                if not artifact.exists():
                    raise FileNotFoundError(f"Missing saved artifact: {artifact}")

            _, test_file = get_dataset_files(robot, version, dataset_dir)
            X_test_raw, y_test_raw = load_data([test_file], cfg["input_cols"], cfg["target_cols"])

            scaler_x = joblib.load(scaler_x_path)
            scaler_y = joblib.load(scaler_y_path)
            model = tf.keras.models.load_model(model_path, compile=False)

            y_test_scaled = scaler_y.transform(y_test_raw)
            y_pred_scaled, y_pred_raw = predict_joint_displacement(
                model, scaler_x, scaler_y, X_test_raw
            )

            rows.append({
                "Robot": robot,
                "Version": version,
                "Test Samples": len(X_test_raw),
                "Test R2 (Scaled)": r2_score(y_test_scaled, y_pred_scaled),
                "Test MSE (Scaled)": mean_squared_error(y_test_scaled, y_pred_scaled),
                "Test R2 (Raw)": r2_score(y_test_raw, y_pred_raw),
                "Test MSE (Raw)": mean_squared_error(y_test_raw, y_pred_raw),
            })

    return pd.DataFrame(rows)


def main() -> None:
    """CLI entry point for evaluating saved models."""
    parser = argparse.ArgumentParser(description="Evaluate pre-trained robot control models.")
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=list(ROBOT_CONFIGS.keys()),
        default=list(ROBOT_CONFIGS.keys()),
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        choices=["v1", "v2"],
        default=["v1", "v2"],
    )
    args = parser.parse_args()

    summary = evaluate_saved_models(args.robots, args.versions)
    print("\n=== Pre-trained Neural Network Test Evaluation ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
