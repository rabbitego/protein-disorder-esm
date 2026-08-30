from __future__ import annotations

import numpy as np

from src.metrics.metrics import summarize_metrics


def evaluate_predictions(y_true: list[int], y_score: list[float], threshold: float = 0.5) -> dict:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    return summarize_metrics(y_true_arr, y_score_arr, threshold=threshold)
