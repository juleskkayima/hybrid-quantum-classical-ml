# Research report: Hybrid Quantum-Classical Classification

## Abstract
State the research question, models, dataset, evaluation protocol, principal
results, and main limitation. Do not claim quantum advantage.

## 1. Introduction
Explain hybrid quantum-classical learning and why variational circuits are studied.

## 2. Research question and hypotheses
- RQ1: Can the VQC learn the Iris classification task?
- RQ2: How does it compare with an MLP under the same split?
- RQ3: What are the runtime and circuit-structure trade-offs?

## 3. Methods
Describe the Iris data, stratified split, preprocessing, VQC, MLP, optimiser,
hyperparameters, simulator, and metrics.

## 4. Results
Insert the actual values from `results/metrics.json`. Include both confusion
matrices and the metric comparison figure.

## 5. Discussion
Interpret class-wise errors, generalisation, runtime, circuit depth estimate,
and differences between the model families.

## 6. Limitations
Discuss small dataset size, classical simulation, single-split variability,
noise omission, and lack of evidence for quantum advantage.

## 7. Conclusion and future work
Summarise what the experiment supports. Propose multi-seed evaluation and
noise-aware simulation as follow-up experiments.

## Reproducibility statement
Record software versions, hardware, seed, and exact command used.
