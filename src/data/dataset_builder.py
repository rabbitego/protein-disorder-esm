from __future__ import annotations

import csv
from pathlib import Path

from src.data.loaders import load_protein_data


def prepare_processed_dataset(raw_dir: str | Path, output_dir: str | Path | None = None) -> list[dict[str, str | list[int]]]:
    """Convert raw FASTA/CSV label files into a processed table used by the training pipeline."""
    raw_path = Path(raw_dir)
    if output_dir is None:
        output_dir = raw_path.parent / "processed"
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sequences, labels = load_protein_data(raw_path)
    rows: list[dict[str, str | list[int]]] = []

    for index, (sequence, label_vector) in enumerate(zip(sequences, labels), start=1):
        cleaned_sequence = "".join(ch for ch in sequence.upper() if ch.isalpha())
        cleaned_label = [int(value) for value in label_vector]
        if len(cleaned_label) < len(cleaned_sequence):
            cleaned_label += [0] * (len(cleaned_sequence) - len(cleaned_label))
        if len(cleaned_label) > len(cleaned_sequence):
            cleaned_label = cleaned_label[: len(cleaned_sequence)]
        rows.append({"id": f"P{index:04d}", "sequence": cleaned_sequence, "label": cleaned_label})

    csv_path = out_path / "processed_dataset.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "sequence", "label"])
        for row in rows:
            writer.writerow([row["id"], row["sequence"], " ".join(str(v) for v in row["label"])])

    return rows


def main() -> None:
    prepare_processed_dataset("data/raw", "data/processed")
    print("Processed dataset written to data/processed/processed_dataset.csv")


if __name__ == "__main__":
    main()
