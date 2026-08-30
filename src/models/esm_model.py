from __future__ import annotations

import torch
import torch.nn as nn

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:  # pragma: no cover - graceful fallback for minimal envs
    AutoModel = None
    AutoTokenizer = None

from src.config import DEFAULT_CONFIG


class ESMDisorderModel(nn.Module):
    """Fine-tuning wrapper around ESM-1B for residue-level disorder prediction.

    In demo mode, it falls back to a lightweight embedding + GRU model so the project can run
    without downloading the full ESM checkpoint.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CONFIG.model.model_name,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        demo_mode: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.demo_mode = demo_mode

        if self.demo_mode:
            vocab_size = 30
            self.embedding = nn.Embedding(vocab_size, 32)
            self.encoder = nn.GRU(32, 64, batch_first=True, bidirectional=True)
            self.classifier = nn.Sequential(
                nn.Linear(128, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            self.tokenizer = None
            return

        if AutoModel is None or AutoTokenizer is None:
            raise ImportError("transformers is required for non-demo ESM mode.")

        self.esm = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.classifier = nn.Sequential(
            nn.Linear(self.esm.config.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        if self.demo_mode:
            x = self.embedding(input_ids)
            seq_out, _ = self.encoder(x)
            logits = self.classifier(seq_out)
            return torch.sigmoid(logits.squeeze(-1))

        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        logits = self.classifier(hidden)
        return torch.sigmoid(logits.squeeze(-1))

    def encode_sequence(self, sequence: str):
        if self.tokenizer is None:
            raise RuntimeError("encode_sequence() is only available in non-demo ESM mode.")
        return self.tokenizer(sequence, return_tensors="pt")
