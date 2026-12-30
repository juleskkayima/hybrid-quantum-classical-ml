"""Run the complete VQC-versus-MLP Iris experiment."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from hybrid_qml.data import load_iris_data
from hybrid_qml.models import VariationalQuantumClassifier, build_classical_baseline
from hybrid_qml.visualization import save_comparison, save_confusion_matrices


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def calculate_metrics(y_true, predictions, training_seconds: float) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_precision": float(precision_score(y_true, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "training_time_seconds": float(training_seconds),
    }


def run_experiment():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    data = load_iris_data()

    vqc = VariationalQuantumClassifier(n_qubits=4, n_layers=2, epochs=35, learning_rate=0.03)
    start = time.perf_counter()
    vqc.fit(data.X_train, data.y_train)
    vqc_seconds = time.perf_counter() - start
    vqc_probabilities = vqc.predict_proba(data.X_test)
    vqc_predictions = np.argmax(vqc_probabilities, axis=1)

    mlp = build_classical_baseline()
    start = time.perf_counter()
    mlp.fit(data.X_train, data.y_train)
    mlp_seconds = time.perf_counter() - start
    mlp_predictions = mlp.predict(data.X_test)

    metrics = {
        "experiment": "Iris three-class classification",
        "dataset": "scikit-learn Iris",
        "test_size": 0.30,
        "random_state": 42,
        "vqc_architecture": vqc.circuit_depth_estimate(),
        "vqc": calculate_metrics(data.y_test, vqc_predictions, vqc_seconds),
        "mlp": calculate_metrics(data.y_test, mlp_predictions, mlp_seconds),
        "interpretation": (
            "Simulation on a classical computer; this experiment does not establish "
            "quantum advantage. Compare results only under the stated split and settings."
        ),
    }

    with (RESULTS / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    predictions = pd.DataFrame({
        "sample_index_in_test_split": np.arange(len(data.y_test)),
        "true_label": data.y_test,
        "vqc_prediction": vqc_predictions,
        "mlp_prediction": mlp_predictions,
        "vqc_probability_setosa": vqc_probabilities[:, 0],
        "vqc_probability_versicolor": vqc_probabilities[:, 1],
        "vqc_probability_virginica": vqc_probabilities[:, 2],
    })
    predictions.to_csv(RESULTS / "predictions.csv", index=False)

    save_comparison(metrics, FIGURES / "model_comparison.png")
    save_confusion_matrices(
        data.y_test, vqc_predictions, mlp_predictions,
        data.class_names, FIGURES / "confusion_matrices.png"
    )
    vqc.draw(FIGURES / "vqc_circuit.png")

    print("\n=== TEST-SET RESULTS ===")
    for model_name in ("vqc", "mlp"):
        print(f"\n{model_name.upper()}")
        for key, value in metrics[model_name].items():
            print(f"{key}: {value:.4f}")
    print("\nSaved metrics, predictions, comparison plots, and circuit diagram.")
    return metrics


if __name__ == "__main__":
    run_experiment()
