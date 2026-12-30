# Experiment protocol

1. Create a clean Python environment and install the declared dependencies.
2. Record Python, PennyLane, NumPy, scikit-learn, and operating-system versions.
3. Run `python -m hybrid_qml.experiment` from the repository root.
4. Do not change the train/test split between the VQC and MLP.
5. Preserve `results/metrics.json`, `results/predictions.csv`, and generated figures.
6. Run `python -m pytest -q`.
7. For a stronger study, repeat across several seeds and report mean and standard
   deviation. Keep a record of all seeds and hyperparameters.
8. Do not select hyperparameters using the test set. Use a validation set or
   nested/cross-validation protocol for tuning.
9. Distinguish simulator runtime from quantum hardware execution time.
10. Discuss negative or inconclusive findings honestly.
