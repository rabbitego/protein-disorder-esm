from __future__ import annotations

import logging

import torch
from torch import nn

from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def _prepare_demo_batch(sequences: list[str], labels: list[list[int]], max_length: int = 64):
    """Convert demo protein sequences into integer tensors and a label vector per item."""
    vocab = {aa: i + 1 for i, aa in enumerate(sorted(set("".join(sequences))))}
    vocab.setdefault("X", 0)

    encoded = []
    targets = []
    for seq, lab in zip(sequences, labels):
        padded_seq = list(seq[:max_length].ljust(max_length, "X"))
        encoded.append([vocab.get(ch, 0) for ch in padded_seq])
        target = lab[:max_length] + [0] * max(0, max_length - len(lab))
        targets.append(target)

    return torch.tensor(encoded, dtype=torch.long), torch.tensor(targets, dtype=torch.float32)


def _prepare_real_batch(sequences: list[str], labels: list[list[int]], tokenizer, max_length: int = 128):
    """Prepare real protein sequences and residue-level labels for ESM-style fine-tuning.

    ESM adds BOS/EOS special tokens, so each residue label must be shifted to match the
    tokenizer output positions while the padded positions stay at zero.
    """
    encoded = tokenizer(
        sequences,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    padded_targets = []
    for seq, lab in zip(sequences, labels):
        residue_labels = [0] + [int(v) for v in lab[: max_length - 2]] + [0]
        if len(residue_labels) < max_length:
            residue_labels = residue_labels + [0] * (max_length - len(residue_labels))
        padded_targets.append(residue_labels[:max_length])

    targets = torch.tensor(padded_targets, dtype=torch.float32)
    return encoded, targets


def train_model(model, sequences: list[str], labels: list[list[int]], device: str = "cpu", epochs: int = 2, lr: float = 1e-3):
    """Train the demo ESM-like residue predictor on synthetic protein data."""
    model.to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    inputs, targets = _prepare_demo_batch(sequences, labels)
    inputs = inputs.to(device)
    targets = targets.to(device)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(inputs)
        if outputs.shape != targets.shape:
            outputs = outputs.view_as(targets)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        logger.info("Epoch %s | loss=%.4f", epoch + 1, float(loss.item()))

    return model


def train_real_model(model, sequences: list[str], labels: list[list[int]], tokenizer, device: str = "cpu", epochs: int = 2, lr: float = 1e-4, max_length: int = 128):
    """Train a residue-level ESM model on actual protein token sequences and labels."""
    model.to(device)
    criterion = nn.BCELoss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        tokenized, targets = _prepare_real_batch(sequences, labels, tokenizer, max_length=max_length)
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)
        targets = targets.to(device)

        outputs = model(input_ids, attention_mask)
        valid_positions = attention_mask.bool()
        valid_outputs = outputs[valid_positions]
        valid_targets = targets[valid_positions]

        if valid_outputs.numel() == 0:
            continue

        loss = criterion(valid_outputs, valid_targets).mean()
        loss.backward()
        optimizer.step()
        logger.info("Epoch %s | loss=%.4f", epoch + 1, float(loss.item()))

    return model


def train_demo_model(model, sequences: list[str], labels: list[list[int]], device: str = "cpu"):
    return train_model(model, sequences, labels, device=device, epochs=DEFAULT_CONFIG.model.epochs, lr=DEFAULT_CONFIG.model.learning_rate)
