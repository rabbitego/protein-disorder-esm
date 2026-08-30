from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DEFAULT_CONFIG
from src.data.loaders import generate_demo_dataset, load_protein_data
from src.models.esm_model import ESMDisorderModel
from src.training.train import train_demo_model, train_real_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ESM-style disorder predictor in demo or real mode.")
    parser.add_argument("--mode", choices=["demo", "real"], default="demo")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.model.epochs)
    parser.add_argument("--demo-size", type=int, default=12)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-length", type=int, default=48)
    args = parser.parse_args()

    if args.mode == "demo":
        sequences, labels = generate_demo_dataset(n_samples=args.demo_size, max_length=args.max_length)
        model = ESMDisorderModel(demo_mode=True)
        trained_model = train_demo_model(model, sequences, labels, device="cpu")
        print("Demo mode is active so the project runs immediately without a downloaded ESM checkpoint.")
    else:
        if args.data_dir.exists():
            sequences, labels = load_protein_data(args.data_dir)
            print(f"Loaded {len(sequences)} proteins from {args.data_dir}.")
        else:
            sequences, labels = generate_demo_dataset(n_samples=args.demo_size, max_length=args.max_length)
            print(f"No dataset found at {args.data_dir}; falling back to synthetic demo data for real-mode smoke testing.")

        model = ESMDisorderModel(demo_mode=False)
        trained_model = train_real_model(model, sequences, labels, tokenizer=model.tokenizer, device="cpu", epochs=args.epochs, lr=DEFAULT_CONFIG.model.learning_rate, max_length=min(128, max(len(s) for s in sequences) if sequences else 128))
        print("Real ESM fine-tuning mode is active.")

    print(f"Training complete on {len(sequences)} proteins.")
    print(f"Loaded model: {DEFAULT_CONFIG.model.model_name}")
    print(f"Model parameters: {sum(p.numel() for p in trained_model.parameters()):,}")


if __name__ == "__main__":
    main()
