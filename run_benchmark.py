from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines.iupred_baseline import hydropathy_baseline_scores
from src.data.dataset_builder import prepare_processed_dataset
from src.data.loaders import generate_demo_dataset, load_protein_data
from src.metrics.metrics import summarize_metrics
from src.models.esm_model import ESMDisorderModel
from src.training.train import train_demo_model


def _encode_sequence(sequence: str, max_length: int = 64) -> torch.Tensor:
    vocab = {aa: i + 1 for i, aa in enumerate(sorted(set(sequence)))}
    vocab.setdefault("X", 0)
    padded = list(sequence[:max_length].ljust(max_length, "X"))
    return torch.tensor([vocab.get(ch, 0) for ch in padded], dtype=torch.long).unsqueeze(0)


def _model_predictions(model: ESMDisorderModel, sequences: list[str], max_length: int = 64) -> list[float]:
    all_scores: list[float] = []
    for seq in sequences:
        inputs = _encode_sequence(seq, max_length=max_length)
        with torch.no_grad():
            probs = model(inputs)[0]
        probs = probs[: len(seq)]
        all_scores.extend(float(v) for v in probs.tolist())
    return all_scores


def _run_split_benchmark(sequences: list[str], labels: list[list[int]], mode: str, use_demo_model: bool = True) -> dict:
    y_true = []
    baseline_scores = []
    for seq, lab in zip(sequences, labels):
        seq_scores = hydropathy_baseline_scores(seq)
        y_true.extend(lab)
        baseline_scores.extend(seq_scores)

    model = ESMDisorderModel(demo_mode=use_demo_model)
    if use_demo_model:
        trained_model = train_demo_model(model, sequences, labels, device="cpu")
        model_scores = _model_predictions(trained_model, sequences, max_length=max(32, max(len(seq) for seq in sequences)))
    else:
        from src.training.train import train_real_model
        trained_model = train_real_model(model, sequences, labels, tokenizer=model.tokenizer, device="cpu", epochs=2, lr=1e-4, max_length=min(128, max(len(seq) for seq in sequences) if sequences else 128))
        model_scores = _model_predictions(trained_model, sequences, max_length=min(128, max(len(seq) for seq in sequences) if sequences else 128))

    baseline_metrics = summarize_metrics(np.asarray(y_true), np.asarray(baseline_scores), threshold=0.5)
    model_metrics = summarize_metrics(np.asarray(y_true), np.asarray(model_scores), threshold=0.5)

    result_dir = Path("results")
    result_dir.mkdir(exist_ok=True)
    summary = {"mode": mode, "baseline": baseline_metrics, "model": model_metrics}
    output_name = f"{mode}_benchmark_summary.json"
    (result_dir / output_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{mode.title()} benchmark results:")
    for name, metrics in {"baseline": baseline_metrics, "model": model_metrics}.items():
        print(f"- {name}:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
    print(f"Saved benchmark summary to {result_dir / output_name}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the disorder benchmark in demo or real mode.")
    parser.add_argument("--mode", choices=["demo", "real"], default="demo")
    parser.add_argument("--demo-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=32)
    args = parser.parse_args()

    if args.mode == "demo":
        sequences, labels = generate_demo_dataset(n_samples=args.demo_size, max_length=args.max_length)
        print("Running DEMO benchmark mode.")
        _run_split_benchmark(sequences, labels, mode="demo", use_demo_model=True)
        return

    raw_dir = Path("data/raw")
    prepared = prepare_processed_dataset(raw_dir, "data/processed")
    if not prepared:
        sequences, labels = generate_demo_dataset(n_samples=args.demo_size, max_length=args.max_length)
        print("No real dataset found; falling back to DEMO benchmark mode.")
        _run_split_benchmark(sequences, labels, mode="demo", use_demo_model=True)
        return

    sequences, labels = load_protein_data(raw_dir)
    print("Running REAL benchmark mode.")
    _run_split_benchmark(sequences, labels, mode="real", use_demo_model=False)


if __name__ == "__main__":
    main()
