"""Classification and early-warning metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .config import STEP_MIN
from .features import flood_onsets


def binary_metrics(y: np.ndarray, alert: np.ndarray, score: np.ndarray | None = None) -> dict:
    y, alert = y.ravel().astype(bool), alert.ravel().astype(bool)
    tp = int((y & alert).sum()); fp = int((~y & alert).sum()); fn = int((y & ~alert).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    out = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12),
           "f2": 5 * p * r / max(4 * p + r, 1e-12), "alert_rate": float(alert.mean()),
           "tp": tp, "fp": fp, "fn": fn, "positives": int(y.sum()), "rows": int(y.size)}
    if score is not None:
        out["pr_auc"] = float(average_precision_score(y, score.ravel()))
    return out


def lead_times(flooded: np.ndarray, alert: np.ndarray, valid_steps: np.ndarray, horizon: int = 8) -> dict:
    """Event-level early warning.

    For every flood onset (segment goes from dry for >= 1 h to flooded at t0) we
    look for alerts issued in [t0 - horizon, t0 - 1] (each alert covers the next
    `horizon` steps). Lead time = minutes between the *earliest* such alert and t0.
    """
    T = alert.shape[0]   # alert rows correspond to valid_steps = 0..T-1
    assert np.array_equal(valid_steps, np.arange(T))
    on = flood_onsets(flooded)
    on = on[(on[:, 0] >= horizon) & (on[:, 0] < T)]
    lead = np.zeros(len(on))
    for k in range(horizon, 0, -1):         # earliest alert first
        hit = alert[on[:, 0] - k, on[:, 1]] & (lead == 0)
        lead[hit] = k * STEP_MIN
    detected = lead > 0
    return {"events": int(len(on)), "events_detected": int(detected.sum()),
            "event_recall": float(detected.mean()) if len(on) else 0.0,
            "mean_lead_min": float(lead[detected].mean()) if detected.any() else 0.0,
            "median_lead_min": float(np.median(lead[detected])) if detected.any() else 0.0}


def threshold_for_recall(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Highest threshold whose recall >= target (computed on validation data)."""
    pos = np.sort(score.ravel()[y.ravel().astype(bool)])
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[k]) if len(pos) else 0.5
