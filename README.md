# Protein Disorder Prediction via ESM Fine-Tuning [2026]

A protein sequence modeling project for predicting intrinsically disordered regions using a fine-tuned ESM-1B model and benchmarking against the IUPred3 baseline.

## Goal

Predict residue-level disorder labels from protein sequences using a transformer-based protein language model, then compare performance against a classical baseline using ROC-AUC, PR-AUC, and MCC.

## Project structure

```text
protein-disorder-esm/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loaders.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── esm_model.py
│   │   └── heads.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── metrics.py
│   └── utils/
│       ├── __init__.py
│       └── logging.py
├── requirements.txt
├── .gitignore
├── run_training.py
└── run_evaluation.py
```

## Key ideas

- Use ESM-1B embeddings as a strong base representation for protein sequences.
- Add a residue-level prediction head for disorder classification.
- Fine-tune on DisProt / MobiDB residue annotations.
- Compare against IUPred3 predictions.
- Evaluate with ROC-AUC, PR-AUC, and MCC.

## Typical workflow

1. Download or prepare protein sequences and target labels.
2. Build residue-level training examples per protein.
3. Fine-tune ESM-1B on the disorder labels.
4. Compute predictions on validation/test proteins.
5. Benchmark against IUPred3.
6. Plot metrics and report improvements.

## Main files to edit first

- `src/config.py` for model and training configuration
- `src/data/loaders.py` for dataset loading
- `src/data/preprocessing.py` for sequence/label preparation
- `src/models/esm_model.py` for the ESM-based model head
- `src/training/train.py` for the training loop
- `src/training/evaluate.py` for benchmarking and metrics

## Suggested datasets

- DisProt
- MobiDB
- IUPred3 predictions for baseline comparison

## Environment

This project is designed for Python 3.10+ and PyTorch-based protein modeling workflows.

## Next steps

- Add dataset ingestion and preprocessing logic
- Implement a residue-level ESM head
- Build training and evaluation scripts
- Compare IUPred3 vs fine-tuned ESM performance

## Demo vs Real mode

This project intentionally keeps two benchmark tracks separate:

- demo mode: uses synthetic protein sequences and labels to validate pipeline logic quickly
- real mode: loads actual protein annotation files and runs the same benchmark on real residue labels

This makes the comparison easier to interpret. A person can see the synthetic baseline and the real benchmark separately, without mixing the two.

## Benchmarking baseline

The project includes a lightweight disorder baseline inspired by IUPred-style heuristics. It scores residues by their intrinsic disorder propensity and compares that baseline against the trained ESM-style model on the same labels.
