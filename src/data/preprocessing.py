from __future__ import annotations

from typing import List


def pad_sequence(sequence: str, max_length: int, pad_token: str = "X") -> str:
    """Pad a protein sequence to a fixed maximum length."""
    if len(sequence) >= max_length:
        return sequence[:max_length]
    return sequence + pad_token * (max_length - len(sequence))


def normalize_residue_labels(sequence: str, labels: List[int], max_length: int | None = None) -> List[int]:
    """Align a residue-level label vector to the sequence length, padding or truncating as needed."""
    if len(labels) < len(sequence):
        labels = labels + [0] * (len(sequence) - len(labels))
    labels = labels[: len(sequence)]
    if max_length is not None:
        if len(labels) < max_length:
            labels = labels + [0] * (max_length - len(labels))
        labels = labels[:max_length]
    return labels


def build_residue_labels(sequence: str, labels: List[int], max_length: int) -> List[int]:
    """Trim or pad residue-level labels to match the model input length."""
    return normalize_residue_labels(sequence, labels, max_length=max_length)


def split_train_val_test(sequences: List[str], labels: List[List[int]], train_ratio: float = 0.8, val_ratio: float = 0.1):
    """Basic deterministic split placeholder for protein-level data."""
    if not 0.0 < train_ratio < 1.0 or not 0.0 < val_ratio < 1.0:
        raise ValueError("Train and validation ratios must be between 0 and 1.")

    total = len(sequences)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_seq = sequences[:train_end]
    train_labels = labels[:train_end]
    val_seq = sequences[train_end:val_end]
    val_labels = labels[train_end:val_end]
    test_seq = sequences[val_end:]
    test_labels = labels[val_end:]

    return (train_seq, train_labels), (val_seq, val_labels), (test_seq, test_labels)


def token_to_index(token: str, mapping: dict[str, int]) -> int:
    return mapping.get(token, mapping.get("X", 0))


def encode_sequences(sequences: list[str], max_length: int = 128) -> tuple[list[list[int]], dict[str, int]]:
    """A simple amino-acid token encoder for the demo path."""
    vocab = {aa: i + 1 for i, aa in enumerate(sorted(set("".join(sequences))))}
    vocab.setdefault("X", 0)

    encoded = []
    for seq in sequences:
        padded = pad_sequence(seq, max_length)
        encoded.append([token_to_index(ch, vocab) for ch in padded])
    return encoded, vocab
