"""Variational quantum classifier and classical neural-network baseline."""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.neural_network import MLPClassifier


class VariationalQuantumClassifier:
    """Small three-class VQC using four qubits and trainable entangling layers.

    Four input features are encoded as single-qubit Y rotations. The circuit
    returns three Pauli-Z expectation values; a classical softmax maps these
    values to three class probabilities.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        learning_rate: float = 0.03,
        epochs: int = 35,
        random_seed: int = 7,
    ):
        if n_qubits != 4:
            raise ValueError("This Iris implementation expects exactly 4 qubits/features.")
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1.")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_seed = random_seed
        self.device = qml.device("default.qubit", wires=n_qubits)
        self.weights = None
        self.loss_history: list[float] = []

        @qml.qnode(self.device, interface="autograd")
        def circuit(features, weights):
            qml.AngleEmbedding(features, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return tuple(qml.expval(qml.PauliZ(i)) for i in range(3))

        self._circuit = circuit

    @staticmethod
    def _softmax(logits):
        shifted = logits - pnp.max(logits, axis=1, keepdims=True)
        exp_values = pnp.exp(shifted)
        return exp_values / pnp.sum(exp_values, axis=1, keepdims=True)

    def _probabilities_autograd(self, X, weights):
        rows = []
        for sample in X:
            outputs = self._circuit(sample, weights)
            rows.append(pnp.stack(outputs))
        logits = pnp.stack(rows)
        return self._softmax(logits)

    def _loss(self, weights, X, y):
        probabilities = self._probabilities_autograd(X, weights)
        selected = probabilities[pnp.arange(len(y)), y]
        return -pnp.mean(pnp.log(selected + 1e-8))

    def fit(self, X, y):
        X = pnp.array(X, requires_grad=False)
        y = pnp.array(y, dtype=int, requires_grad=False)
        rng = np.random.default_rng(self.random_seed)
        initial = 0.05 * rng.standard_normal((self.n_layers, self.n_qubits, 3))
        self.weights = pnp.array(initial, requires_grad=True)

        optimizer = qml.AdamOptimizer(stepsize=self.learning_rate)
        self.loss_history = []

        for _ in range(self.epochs):
            self.weights, cost = optimizer.step_and_cost(
                lambda w: self._loss(w, X, y), self.weights
            )
            self.loss_history.append(float(cost))

        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise RuntimeError("Call fit before predict_proba.")
        X = pnp.array(X, requires_grad=False)
        probabilities = self._probabilities_autograd(X, self.weights)
        return np.asarray(probabilities, dtype=float)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def circuit_depth_estimate(self) -> dict[str, int]:
        """Return transparent architecture-level gate-count estimates.

        Counts exclude simulator decomposition details and are not a hardware
        transpilation depth. Each StronglyEntanglingLayers block has one
        Rot per wire and a ring of entangling CNOTs.
        """
        embedding_rotations = self.n_qubits
        trainable_rotations = self.n_layers * self.n_qubits * 3
        entanglers = self.n_layers * self.n_qubits
        total = embedding_rotations + trainable_rotations + entanglers
        return {
            "qubits": self.n_qubits,
            "variational_layers": self.n_layers,
            "embedding_rotations": embedding_rotations,
            "trainable_rotation_parameters": trainable_rotations,
            "entangling_gates_estimate": entanglers,
            "gate_count_estimate": total,
        }

    def draw(self, filename: str | None = None):
        """Draw the circuit for a representative input and trained weights."""
        if self.weights is None:
            sample_weights = pnp.zeros((self.n_layers, self.n_qubits, 3))
        else:
            sample_weights = self.weights
        drawer = qml.draw_mpl(self._circuit)
        fig, _ = drawer(pnp.zeros(self.n_qubits), sample_weights)
        if filename:
            fig.savefig(filename, dpi=180, bbox_inches="tight")
        return fig


def build_classical_baseline(random_seed: int = 42) -> MLPClassifier:
    """Create a fixed, documented classical MLP baseline."""
    return MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.01,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=random_seed,
    )
