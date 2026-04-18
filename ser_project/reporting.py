from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from ser_project.utils import ensure_dir, save_json


def save_history_artifacts(history: dict[str, list[float]], metrics_dir: Path, plots_dir: Path) -> None:
    ensure_dir(metrics_dir)
    ensure_dir(plots_dir)
    save_json(metrics_dir / "training_history.json", history)

    plt.figure(figsize=(8, 5))
    plt.plot(history["accuracy"], label="Train Accuracy")
    plt.plot(history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "training_accuracy.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "training_loss.png", dpi=300)
    plt.close()


def save_evaluation_artifacts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    metrics_dir: Path,
    plots_dir: Path,
) -> dict[str, float]:
    ensure_dir(metrics_dir)
    ensure_dir(plots_dir)

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    conf_mat = confusion_matrix(y_true, y_pred)

    (metrics_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    save_json(metrics_dir / "classification_report.json", report_dict)
    save_json(metrics_dir / "confusion_matrix.json", conf_mat.tolist())

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        conf_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    summary = {
        "accuracy": float(report_dict["accuracy"]),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
    }
    save_json(metrics_dir / "evaluation_summary.json", summary)
    return summary
