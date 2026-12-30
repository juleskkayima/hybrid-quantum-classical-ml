# Hybrid Quantum-Classical Machine Learning for Classification

**Research project:** Design and Evaluation of a Hybrid Quantum-Classical Machine Learning Model for Classification

This repository implements and evaluates a Variational Quantum Classifier (VQC) against a classical neural-network baseline on the three-class Iris classification task.

The experiment is designed to be reproducible and educational. It does **not** claim quantum advantage. Both models run on a classical computer; the quantum circuit is simulated using PennyLane's `default.qubit` device.

## Research questions

1. Can a trainable variational quantum circuit learn a three-class classification task?
2. How does its test-set performance compare with a classical multilayer perceptron (MLP)?
3. What are the training-time and circuit-complexity trade-offs in this small simulation?

## Methods

- Dataset: Iris (150 samples, four numerical features, three classes).
- Split: stratified 70% training / 30% test, random seed 42.
- Preprocessing: `StandardScaler` followed by `MinMaxScaler(feature_range=(0, π))`; both scalers are fitted on training data only.
- Quantum model: four-qubit angle embedding followed by trainable strongly-entangling layers; three Pauli-Z expectation values are converted to class probabilities using softmax.
- Classical baseline: scikit-learn `MLPClassifier` using the same processed features and train/test split.
- Metrics: accuracy, macro precision, macro recall, macro F1, and training time.
- Simulator: PennyLane `default.qubit`.

## Repository structure

```text
hybrid-quantum-classical-ml/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── src/hybrid_qml/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── experiment.py
│   └── visualization.py
├── notebooks/
│   └── 01_hybrid_quantum_classical_classification.ipynb
├── tests/
│   └── test_project.py
├── docs/
│   ├── methodology.md
│   ├── experiment_protocol.md
│   └── research_report_template.md
├── results/
└── figures/
```

## Setup in VS Code (Windows PowerShell)

Open this repository folder in VS Code, then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell blocks activation, run this once in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Select the `.venv` interpreter in VS Code. Install the Microsoft **Python** and **Jupyter** extensions if they are not already installed.

## Run the experiment

From the repository root:

```powershell
python -m hybrid_qml.experiment
```

The run writes:
- `results/metrics.json`
- `results/predictions.csv`
- `figures/model_comparison.png`
- `figures/confusion_matrices.png`
- `figures/vqc_circuit.png`

The first VQC run can take several minutes because the circuit is simulated and differentiated repeatedly.

## Run the tests

```powershell
python -m pytest -q
```

## Open the notebook

Open `notebooks/01_hybrid_quantum_classical_classification.ipynb`, select the project's `.venv` kernel, and run cells from top to bottom.

## Important interpretation notes

- Iris is a small demonstration dataset, not evidence that quantum machine learning is superior.
- A simulator executes quantum-circuit mathematics on classical hardware. It is not a quantum computer.
- Training time depends on the computer, software versions, and simulator implementation.
- The VQC and MLP have different model structures and optimisation procedures. Report the comparison transparently rather than implying perfectly matched capacity.
- A small test set means metric values can change noticeably with the split and random seed.
- This experiment does not model hardware noise. A future extension could add noise channels and compare ideal versus noisy simulation.

## Reproducibility

The default experiment uses fixed random seeds. Record your Python version, package versions, hardware, and exact command when publishing results. Do not edit reported metrics manually.

## Research extensions

1. Repeat the experiment across multiple stratified random seeds and report mean ± standard deviation.
2. Add a noise model and study how noise affects classification.
3. Compare angle embedding with amplitude embedding.
4. Vary the number of qubits and variational layers.
5. Compare against logistic regression and support vector machine baselines.
6. Investigate larger datasets only after establishing a sound experimental protocol.

## Citation

See `CITATION.cff`. Cite PennyLane and scikit-learn when using their software in academic work.
