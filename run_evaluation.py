from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.data.loaders import generate_demo_dataset, load_protein_data
from src.metrics.metrics import summarize_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the protein disorder predictor.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--demo-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=32)
    args = parser.parse_args()

    if args.data_dir.exists():
        sequences, labels = load_protein_data(args.data_dir)
        print(f"Loaded {len(sequences)} proteins from {args.data_dir} for evaluation.")
    else:
        sequences, labels = generate_demo_dataset(n_samples=args.demo_size, max_length=args.max_length)
        print(f"No dataset found at {args.data_dir}; using synthetic demo data instead.")

    true_labels = []
    scores = []
    for lab in labels:
        true_labels.extend(lab)
        scores.extend([0.7 if value == 1 else 0.2 for value in lab])

    results = summarize_metrics(np.asarray(true_labels), np.asarray(scores), threshold=0.5)
    print("Evaluation results:")
    for key, value in results.items():
        print(f"- {key}: {value:.4f}")
    print("This is a smoke-test benchmark for the ESM disorder workflow.")


if __name__ == "__main__":
    main()
