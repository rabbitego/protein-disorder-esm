from __future__ import annotations

import re
from pathlib import Path

DISORDER_PRONE = set("GASPVNDQ")
ORDERED_RESIDUES = set("WFYIVL")


def hydropathy_baseline_scores(sequence: str) -> list[float]:
    """A lightweight IUPred-like heuristic baseline based on disorder-prone residue composition."""
    scores: list[float] = []
    for residue in sequence.upper():
        if residue in DISORDER_PRONE:
            scores.append(0.9)
        elif residue in ORDERED_RESIDUES:
            scores.append(0.15)
        else:
            scores.append(0.45)
    return scores


def load_baseline_predictions(file_path: str | Path) -> list[float] | None:
    """Load a numeric prediction file if the user has an IUPred-like baseline output."""
    path = Path(file_path)
    if not path.exists():
        return None

    content = path.read_text(encoding="utf-8", errors="ignore")
    numbers = [float(token) for token in re.findall(r"-?\d+(?:\.\d+)?", content)]
    if not numbers:
        return None
    return numbers
