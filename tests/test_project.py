import numpy as np
import pytest

from hybrid_qml.data import load_iris_data
from hybrid_qml.models import VariationalQuantumClassifier, build_classical_baseline
from hybrid_qml.experiment import calculate_metrics


def test_iris_split_shapes_and_classes():
    data = load_iris_data()
    assert data.X_train.shape == (105, 4)
    assert data.X_test.shape == (45, 4)
    assert set(np.unique(data.y_train)) == {0, 1, 2}
    assert set(np.unique(data.y_test)) == {0, 1, 2}


def test_preprocessed_features_are_finite_and_bounded():
    data = load_iris_data()
    assert np.isfinite(data.X_train).all()
    assert np.isfinite(data.X_test).all()
    assert data.X_train.min() >= 0.0
    assert data.X_train.max() <= np.pi + 1e-9


def test_vqc_output_probability_shape_and_normalisation():
    data = load_iris_data()
    model = VariationalQuantumClassifier(n_layers=1, epochs=1)
    model.fit(data.X_train[:9], data.y_train[:9])
    probabilities = model.predict_proba(data.X_test[:5])
    assert probabilities.shape == (5, 3)
    assert np.all(probabilities >= 0.0)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_vqc_rejects_wrong_qubit_count():
    with pytest.raises(ValueError):
        VariationalQuantumClassifier(n_qubits=3)


def test_metric_calculation():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 2, 2])
    result = calculate_metrics(y_true, y_pred, 1.25)
    assert result["accuracy"] == pytest.approx(4 / 6)
    assert 0 <= result["macro_f1"] <= 1
    assert result["training_time_seconds"] == pytest.approx(1.25)


def test_classical_baseline_configuration():
    model = build_classical_baseline()
    assert model.hidden_layer_sizes == (16, 8)
