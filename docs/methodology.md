# Methodology

## Problem formulation

Let each Iris observation be \(x_i \in \mathbb{R}^4\), with class label
\(y_i \in \{0,1,2\}\). The VQC maps four scaled features to four qubits and
returns three expectation values. A classical softmax layer maps those values
to a probability distribution over the three classes.

## Data preparation

The dataset is split using stratification, preserving class proportions.
A `StandardScaler` and then a `MinMaxScaler` are fitted only on the training
partition. The transformed features are mapped to the interval \([0,\pi]\)
for angle embedding. The test partition is transformed with the already-fitted
scalers to avoid information leakage.

## Variational circuit

The circuit uses four qubits:
1. `AngleEmbedding` encodes the four features as Y-axis rotations.
2. Two `StronglyEntanglingLayers` blocks provide trainable single-qubit
   rotations and entangling operations.
3. Three Pauli-Z expectation values are measured.
4. A classical softmax converts the three outputs into class probabilities.

The trainable parameters are optimised using PennyLane's Adam optimiser and
the cross-entropy objective.

## Classical baseline

The baseline is an MLP with hidden layers of 16 and 8 ReLU units. It uses
Adam, early stopping, and the same processed features and train/test split.

## Evaluation

Report accuracy, macro precision, macro recall, macro F1, and training time.
Include confusion matrices. Training time is machine- and software-dependent.
The VQC gate-count summary is an architecture-level estimate, not a compiled
hardware depth or a device execution result.

## Limitations

- Iris is small and comparatively easy.
- The VQC is simulated classically.
- A single split has sampling variability.
- The models have different inductive biases and parameterisations.
- The experiment does not include hardware noise or real quantum hardware.
- Results do not demonstrate quantum advantage or practical speedup.
