"""Plots for experiment reporting."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def save_comparison(metrics: dict, output_path: str | Path):
    names = ["VQC", "Classical MLP"]
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    labels = ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))
    vqc = [metrics["vqc"][key] for key in metric_keys]
    mlp = [metrics["mlp"][key] for key in metric_keys]
    ax.bar(x - width / 2, vqc, width, label=names[0])
    ax.bar(x + width / 2, mlp, width, label=names[1])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, labels)
    ax.set_title("Test-set classification metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_confusion_matrices(y_true, vqc_pred, mlp_pred, class_names, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, vqc_pred, display_labels=class_names, cmap="Blues",
        colorbar=False, ax=axes[0]
    )
    axes[0].set_title("Variational quantum classifier")
    ConfusionMatrixDisplay.from_predictions(
        y_true, mlp_pred, display_labels=class_names, cmap="Greens",
        colorbar=False, ax=axes[1]
    )
    axes[1].set_title("Classical MLP")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
