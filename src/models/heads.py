from __future__ import annotations

import torch
import torch.nn as nn


class ResidueDisorderHead(nn.Module):
    """Simple classification head that maps ESM hidden states to residue disorder probabilities."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.net(hidden_states)
        return torch.sigmoid(logits.squeeze(-1))
