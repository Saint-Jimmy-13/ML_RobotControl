"""Visualization and tabular reporting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score


def _finalize_figure(fig, save_path: Optional[Path] = None, show: bool = True) -> None:
    """Save figure to disk if requested and either display or close it."""
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def display_table(df: pd.DataFrame) -> None:
    """Print a DataFrame cleanly in terminal scripts or display richly in IPython."""
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import display
            display(df)
            return
    except ImportError:
        pass
    print(df.to_string(index=False))


def plot_training_history(
    history,
    title: str = "NN Training",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Plot training and validation MSE loss and MAE over epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title(f"{title} - Loss (MSE)")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.history["mae"], label="Train MAE")
    axes[1].plot(history.history["val_mae"], label="Val MAE")
    axes[1].set_title(f"{title} - Mean Absolute Error")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)


def plot_error_distribution(
    y_true,
    y_pred,
    target_names: list[str],
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Plot residual histograms for each joint target."""
    residuals = y_true - y_pred
    n_outputs = y_true.shape[1]

    fig, axes = plt.subplots(1, n_outputs, figsize=(5 * n_outputs, 4))
    if n_outputs == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        sns.histplot(residuals[:, i], kde=True, ax=ax, bins=30, color="skyblue")
        ax.set_title(f"Residuals: {target_names[i]}")
        ax.set_xlabel("Error (True - Pred)")
        ax.axvline(0, color="r", linestyle="--", linewidth=2)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Error Distribution (Should be centered at 0)", y=1.05)
    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)


def print_per_target_metrics(
    y_true,
    y_pred,
    target_names: list[str],
    save_path: Optional[Path] = None,
    show: bool = True,
) -> pd.DataFrame:
    """Compute, display, and plot R2 and MSE per joint target."""
    print("\n--- Per-Target Performance ---")
    r2_scores = r2_score(y_true, y_pred, multioutput="raw_values")
    mse_scores = mean_squared_error(y_true, y_pred, multioutput="raw_values")

    metrics_df = pd.DataFrame({
        "Joint": target_names,
        "R2 Score": r2_scores,
        "MSE": mse_scores,
    })
    display_table(metrics_df)

    fig = plt.figure(figsize=(8, 4))
    sns.barplot(x="Joint", y="R2 Score", data=metrics_df, palette="viridis")
    plt.title("R2 Score per Joint")
    y_min = min(0.0, float(metrics_df["R2 Score"].min()) - 0.05)
    plt.ylim(y_min, 1.0)
    _finalize_figure(fig, save_path=save_path, show=show)
    return metrics_df


def plot_hyperparameter_performance(
    nn_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    robot_name: str,
    nn_save_path: Optional[Path] = None,
    baseline_save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Plot R2 score and training time across Neural Network and baseline configs."""
    nn_plot = nn_df.copy()
    baseline_plot = baseline_df.copy()
    nn_plot["Config Index"] = range(len(nn_plot))
    baseline_plot["Config Index"] = range(len(baseline_plot))

    if not nn_plot.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.barplot(x="Config Index", y="R2 Score (Val)", data=nn_plot, ax=axes[0], palette="Blues_d")
        axes[0].set_title(f"{robot_name} - NN: R2 Score by Config")
        axes[0].set_ylabel("Validation R2 Score")

        sns.barplot(x="Config Index", y="Training Time (s)", data=nn_plot, ax=axes[1], palette="Reds_d")
        axes[1].set_title(f"{robot_name} - NN: Training Time")
        axes[1].set_ylabel("Time (seconds)")

        plt.suptitle("Neural Network Hyperparameter Search Results", y=1.02)
        plt.tight_layout()
        _finalize_figure(fig, save_path=nn_save_path, show=show)

    if not baseline_plot.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.barplot(
            x="Config Index",
            y="R2 Score (Val)",
            hue="Model",
            data=baseline_plot,
            ax=axes[0],
            dodge=False,
        )
        axes[0].set_title(f"{robot_name} - Baselines: R2 Score")
        axes[0].set_ylabel("Validation R2 Score")
        axes[0].legend(title="Model", loc="lower right")

        sns.barplot(
            x="Config Index",
            y="Training Time (s)",
            hue="Model",
            data=baseline_plot,
            ax=axes[1],
            dodge=False,
        )
        axes[1].set_title(f"{robot_name} - Baselines: Training Time")
        axes[1].set_ylabel("Time (seconds)")
        axes[1].legend(title="Model", loc="upper right")

        plt.suptitle("Baseline Models Hyperparameter Search Results", y=1.02)
        plt.tight_layout()
        _finalize_figure(fig, save_path=baseline_save_path, show=show)


def plot_pred_vs_actual(
    y_true,
    y_pred,
    target_names: list[str],
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Plot true vs predicted joint displacements for each target."""
    n_outputs = y_true.shape[1]
    fig, axes = plt.subplots(1, n_outputs, figsize=(5 * n_outputs, 4))
    if n_outputs == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.3, s=10)
        ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--", lw=2)
        ax.set_title(f"{target_names[i]}: True vs Pred")
        ax.set_xlabel("True dq")
        ax.set_ylabel("Predicted dq")

    plt.tight_layout()
    _finalize_figure(fig, save_path=save_path, show=show)
