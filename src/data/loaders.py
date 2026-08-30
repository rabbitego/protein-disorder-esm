from __future__ import annotations

import random
import re
from pathlib import Path
from typing import List, Tuple


class ProteinDataset:
    """Simple dataset stub for protein sequence and label loading."""

    def __init__(self, sequences: List[str], labels: List[List[int]]):
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.labels[idx]


def _make_demo_sequence(length: int, disorder_bias: float = 0.3) -> str:
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    chars = []
    for i in range(length):
        if random.random() < disorder_bias:
            chars.append(random.choice("GASPVNDQ"))
        else:
            chars.append(random.choice(amino_acids))
    return "".join(chars)


def _parse_label_line(raw: str) -> List[int]:
    """Parse a label line containing 0/1 entries, commas, or whitespace separators."""
    cleaned = raw.strip()
    if not cleaned:
        return []

    tokens = [token for token in re.split(r"[\s,]+", cleaned) if token]
    if not tokens:
        return []

    values: List[int] = []
    for token in tokens:
        if token in {"1", "True", "true"}:
            values.append(1)
        elif token in {"0", "False", "false"}:
            values.append(0)
        else:
            values.extend([1 if ch in {"1", "T", "t"} else 0 for ch in token if ch in {"0", "1", "T", "t", "F", "f"}])

    return values


def _read_fasta_records(data_dir: Path) -> List[Tuple[str, List[int]]]:
    """Read FASTA sequences and optional sidecar label files such as .labels or .disorder."""
    entries: List[Tuple[str, List[int]]] = []
    loaded_stems: set[str] = set()
    fasta_files = sorted(data_dir.glob("*.fasta")) + sorted(data_dir.glob("*.fa")) + sorted(data_dir.glob("*.faa")) + sorted(data_dir.glob("*.fna"))

    for fasta_path in fasta_files:
        if fasta_path.stem in loaded_stems:
            continue
        loaded_stems.add(fasta_path.stem)

        content = fasta_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        sequence_parts: List[str] = []
        for line in content:
            stripped = line.strip()
            if not stripped or stripped.startswith(">"):
                continue
            sequence_parts.append(stripped)
        sequence = "".join(sequence_parts).upper()
        if not sequence:
            continue

        label_path = fasta_path.with_suffix(".labels")
        if not label_path.exists():
            label_path = fasta_path.with_suffix(".disorder")
        if label_path.exists():
            labels = _parse_label_line(label_path.read_text(encoding="utf-8", errors="ignore"))
            if len(labels) < len(sequence):
                labels = labels + [0] * (len(sequence) - len(labels))
            elif len(labels) > len(sequence):
                labels = labels[: len(sequence)]
            entries.append((sequence, labels))
        else:
            entries.append((sequence, [0] * len(sequence)))

    for label_path in sorted(data_dir.glob("*.labels")) + sorted(data_dir.glob("*.disorder")):
        if label_path.stem in loaded_stems:
            continue
        fasta_match = None
        for candidate in sorted(data_dir.glob("*.fasta")) + sorted(data_dir.glob("*.fa")) + sorted(data_dir.glob("*.faa")) + sorted(data_dir.glob("*.fna")):
            if candidate.stem == label_path.stem:
                fasta_match = candidate
                break
        if fasta_match is None:
            continue
        loaded_stems.add(fasta_match.stem)
        sequence = "".join(
            line.strip() for line in fasta_match.read_text(encoding="utf-8", errors="ignore").splitlines() if not line.startswith(">") and line.strip()
        )
        labels = _parse_label_line(label_path.read_text(encoding="utf-8", errors="ignore"))
        if len(labels) < len(sequence):
            labels = labels + [0] * (len(sequence) - len(labels))
        elif len(labels) > len(sequence):
            labels = labels[: len(sequence)]
        entries.append((sequence, labels))

    return entries


def _read_csv_records(data_dir: Path) -> List[Tuple[str, List[int]]]:
    """Read CSV/TSV files that contain protein sequence and residue-level labels in table form."""
    entries: List[Tuple[str, List[int]]] = []
    for csv_path in sorted(data_dir.glob("*.csv")) + sorted(data_dir.glob("*.tsv")):
        with csv_path.open("r", encoding="utf-8", errors="ignore") as handle:
            header_line = handle.readline().strip()
            if not header_line:
                continue
            columns = [column.strip().lower() for column in header_line.replace("\t", ",").split(",")]
            if "sequence" not in columns and "seq" not in columns:
                continue
            seq_index = next((idx for idx, column in enumerate(columns) if column in {"sequence", "seq"}), None)
            label_index = next((idx for idx, column in enumerate(columns) if column in {"label", "labels", "disorder"}), None)
            if seq_index is None:
                continue
            for line in handle:
                if not line.strip():
                    continue
                parts = [part.strip() for part in line.replace("\t", ",").split(",")]
                if len(parts) <= seq_index:
                    continue
                sequence = "".join(ch for ch in parts[seq_index].upper() if ch.isalpha()).strip()
                label_text = ",".join(parts[label_index] if label_index is not None and label_index < len(parts) else parts[-1:])
                if label_index is None:
                    label_text = ",".join(parts[seq_index + 1 :])
                labels = _parse_label_line(label_text)
                if len(labels) < len(sequence):
                    labels = labels + [0] * (len(sequence) - len(labels))
                elif len(labels) > len(sequence):
                    labels = labels[: len(sequence)]
                entries.append((sequence, labels))
    return entries


def generate_demo_dataset(n_samples: int = 12, max_length: int = 48) -> Tuple[List[str], List[List[int]]]:
    """Create a small synthetic protein dataset for smoke-testing the training pipeline.

    This allows the repository to run immediately even before real DisProt/MobiDB data is added.
    """
    sequences: List[str] = []
    labels: List[List[int]] = []

    for _ in range(n_samples):
        seq_length = random.randint(12, max_length)
        seq = _make_demo_sequence(seq_length)
        label = []
        for i, aa in enumerate(seq):
            disorder = 1 if (i % 6 == 0) or aa in "GASPVNDQ" else 0
            label.append(disorder)
        sequences.append(seq)
        labels.append(label)

    return sequences, labels


def load_protein_data(data_dir: str | Path) -> Tuple[List[str], List[List[int]]]:
    """Load processed protein sequences and residue-level disorder labels.

    Supports FASTA/FASTA-like files plus optional sidecar label files, and falls back to
    synthetic demo data when no real data is present.
    """
    data_dir = Path(data_dir)
    sequences: List[str] = []
    labels: List[List[int]] = []

    if data_dir.exists():
        fasta_entries = _read_fasta_records(data_dir)
        csv_entries = _read_csv_records(data_dir)
        for seq, seq_labels in fasta_entries + csv_entries:
            sequences.append(seq)
            labels.append(seq_labels)

    if data_dir.exists():
        for file_path in sorted(data_dir.glob("*.txt")):
            if file_path.stem.endswith("_labels"):
                continue
            content = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if not content:
                continue
            seq_line = next((line.strip() for line in content if line.strip() and not line.startswith(">") and any(ch in line for ch in "ACDEFGHIKLMNPQRSTVWY")), "")
            if not seq_line:
                continue
            label_line = next((line.strip() for line in content if line.strip() and line.replace(" ", "").replace(",", "").replace("\t", "").replace("0", "").replace("1", "") == ""), "")
            if not label_line:
                label_line = content[1].strip() if len(content) > 1 else ""
            seq_labels = _parse_label_line(label_line)
            if len(seq_labels) < len(seq_line):
                seq_labels = seq_labels + [0] * (len(seq_line) - len(seq_labels))
            elif len(seq_labels) > len(seq_line):
                seq_labels = seq_labels[: len(seq_line)]
            sequences.append(seq_line)
            labels.append(seq_labels)

    if not sequences:
        return generate_demo_dataset()

    return sequences, labels
