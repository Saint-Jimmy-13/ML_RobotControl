"""Training pipeline for learning robot inverse differential kinematics."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Allow running both as `python -m src.train` and `python src/train.py`.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATASET_PATH, FIXED_SEED, OUTPUT_PATH, ROBOT_CONFIGS, set_seeds
from src.data import get_dataset_files, load_data, preprocess_data
from src.models import run_nn_training, train_sklearn_models

warnings.filterwarnings("ignore")

DEFAULT_NN_GRID = {
    "hidden_units": [[256, 128, 64], [512, 256, 128, 64], [512, 256, 128, 64, 32]],
    "batch_size": [32, 64],
    "dropout": [0.0],
    "lr": [0.001, 0.01],
}


def run_experiment_for_robot(
    robot_name: str,
    dataset_version: str = "v1",
    dataset_dir: Path = DATASET_PATH,
    output_dir: Path = OUTPUT_PATH,
    plots_dir: Optional[Path] = None,
    show_plots: bool = True,
    save_artifacts: bool = True,
    skip_baselines: bool = False,
    nn_grid: Optional[dict] = None,
    max_epochs: int = 150,
    seed: int = FIXED_SEED,
) -> pd.DataFrame:
    """Run training, hyperparameter search, evaluation, and artifact export for one robot/version."""
    from src.plotting import (
        display_table,
        plot_error_distribution,
        plot_hyperparameter_performance,
        plot_pred_vs_actual,
        plot_training_history,
        print_per_target_metrics,
    )

    print(f"\n{'=' * 80}")
    print(f"STARTING EXPERIMENT: {robot_name} (Dataset {dataset_version})")
    print(f"{'=' * 80}\n")

    train_file, test_file = get_dataset_files(robot_name, dataset_version, dataset_dir)
    cfg = ROBOT_CONFIGS[robot_name]

    X_train_raw, y_train_raw = load_data([train_file], cfg["input_cols"], cfg["target_cols"])
    X_test_raw, y_test_raw = load_data([test_file], cfg["input_cols"], cfg["target_cols"])

    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train_raw, y_train_raw, test_size=0.2, random_state=seed
    )

    X_train, y_train, X_test, y_test, scaler_x, scaler_y = preprocess_data(
        X_train_split, y_train_split, X_test_raw, y_test_raw
    )
    X_val = scaler_x.transform(X_val_split)
    y_val = scaler_y.transform(y_val_split)

    output_dir = Path(output_dir)
    if save_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler_x, output_dir / f"scaler_x_{robot_name}_{dataset_version}.pkl")
        joblib.dump(scaler_y, output_dir / f"scaler_y_{robot_name}_{dataset_version}.pkl")
        print("Scalers saved successfully.")

    print(f"Data Loaded. Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    grid = nn_grid or DEFAULT_NN_GRID
    nn_model, _, nn_history, nn_detailed_results = run_nn_training(
        X_train, y_train, X_val, y_val, grid, max_epochs=max_epochs
    )

    tag = f"{robot_name.lower()}_{dataset_version}"
    plot_training_history(
        nn_history,
        title=f"{robot_name} NN Training",
        save_path=(plots_dir / f"nn_{tag}.png") if plots_dir else None,
        show=show_plots,
    )

    nn_res_df = (
        pd.DataFrame(nn_detailed_results)
        .sort_values(by="R2 Score (Val)", ascending=False)
        .reset_index(drop=True)
    )

    baseline_best_models = {}
    baseline_res_df = pd.DataFrame()
    if not skip_baselines:
        baseline_best_models, baseline_detailed_results = train_sklearn_models(
            X_train, y_train, seed=seed
        )
        baseline_res_df = (
            pd.DataFrame(baseline_detailed_results)
            .sort_values(by="R2 Score (Val)", ascending=False)
            .reset_index(drop=True)
        )

    print(f"\n{'=' * 80}")
    print(f"FULL HYPERPARAMETER SEARCH RESULTS ({robot_name} {dataset_version})")
    print(f"{'=' * 80}")
    display_table(nn_res_df)
    if not baseline_res_df.empty:
        display_table(baseline_res_df)

    plot_hyperparameter_performance(
        nn_res_df,
        baseline_res_df,
        robot_name,
        nn_save_path=(plots_dir / f"hp_nn_{tag}.png") if plots_dir else None,
        baseline_save_path=(plots_dir / f"hp_base_{tag}.png") if plots_dir else None,
        show=show_plots,
    )

    print(f"\n--- Final TEST SET Evaluation ({robot_name} {dataset_version}) ---")
    summary = []
    y_pred_nn = nn_model.predict(X_test, verbose=0)
    summary.append({
        "Model": "Neural Network",
        "R2": r2_score(y_test, y_pred_nn),
        "MSE": mean_squared_error(y_test, y_pred_nn),
    })

    for name, res in baseline_best_models.items():
        y_pred = res["model"].predict(X_test)
        summary.append({
            "Model": name,
            "R2": r2_score(y_test, y_pred),
            "MSE": mean_squared_error(y_test, y_pred),
        })

    summary_df = pd.DataFrame(summary).sort_values(by="R2", ascending=False).reset_index(drop=True)
    display_table(summary_df)

    print_per_target_metrics(
        y_test,
        y_pred_nn,
        cfg["target_cols"],
        save_path=(plots_dir / f"joint_{tag}.png") if plots_dir else None,
        show=show_plots,
    )
    plot_error_distribution(
        y_test,
        y_pred_nn,
        cfg["target_cols"],
        save_path=(plots_dir / f"res_{tag}.png") if plots_dir else None,
        show=show_plots,
    )
    plot_pred_vs_actual(
        y_test,
        y_pred_nn,
        cfg["target_cols"],
        save_path=(plots_dir / f"pred_{tag}.png") if plots_dir else None,
        show=show_plots,
    )

    if save_artifacts:
        model_filename = output_dir / f"best_model_{robot_name}_{dataset_version}.h5"
        nn_model.save(model_filename)
        print(f"\n[INFO] Best Neural Network model saved to: {model_filename}")

    return summary_df


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training experiments."""
    parser = argparse.ArgumentParser(description="Train robot inverse differential kinematics models.")
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=list(ROBOT_CONFIGS.keys()),
        default=list(ROBOT_CONFIGS.keys()),
        help="Robots to train (default: all).",
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        choices=["v1", "v2"],
        default=["v1", "v2"],
        help="Dataset versions to train on (default: v1 v2).",
    )
    parser.add_argument("--epochs", type=int, default=150, help="Maximum NN epochs (default: 150).")
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Skip KNN, Random Forest, and SVR baselines.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoke-test mode (1 NN config, 3 epochs, no baselines, no artifact overwrite).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not overwrite models/scalers in Output/.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional directory to save generated plots.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Run headless without opening interactive plot windows.",
    )
    return parser.parse_args()


def main() -> None:
    """Run configured robot control training experiments."""
    args = parse_args()
    if args.no_show or not os.environ.get("DISPLAY"):
        import matplotlib
        matplotlib.use("Agg")

    from src.plotting import display_table

    set_seeds(FIXED_SEED)
    print("Seed set to:", FIXED_SEED)

    nn_grid = None
    max_epochs = args.epochs
    skip_baselines = args.skip_baselines
    save_artifacts = not args.no_save

    if args.quick:
        nn_grid = {
            "hidden_units": [[256, 128, 64]],
            "batch_size": [64],
            "dropout": [0.0],
            "lr": [0.001],
        }
        max_epochs = min(args.epochs, 3)
        skip_baselines = True
        save_artifacts = False

    results = {}
    for robot in args.robots:
        for version in args.versions:
            results[(robot, version)] = run_experiment_for_robot(
                robot_name=robot,
                dataset_version=version,
                plots_dir=args.plots_dir,
                show_plots=not (args.no_show or not os.environ.get("DISPLAY")),
                save_artifacts=save_artifacts,
                skip_baselines=skip_baselines,
                nn_grid=nn_grid,
                max_epochs=max_epochs,
            )

    print(f"\n{'=' * 80}")
    print("ALL EXPERIMENTS COMPLETE")
    print(f"{'=' * 80}")
    for (robot, version), df in results.items():
        print(f"\n[{robot} - {version}]")
        display_table(df)


if __name__ == "__main__":
    main()
