"""Model loading and batch scoring helpers (LightGBM + rule baseline)."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .config import MODEL_DIR
from .features import FEATURES, City, feature_frame

BASELINE_ELEV_PCT = 0.20


def baseline_score(dyn: dict, city: City, steps: np.ndarray) -> np.ndarray:
    """Score = rain in last hour if the segment is in the lowest 20% of elevation, else 0.
    The rule 'rain_1h > X and elevation in lowest 20%' is this score > X."""
    low = (city.static["elev_pct"].to_numpy() <= BASELINE_ELEV_PCT)[None, :]
    return np.where(low, dyn["rain_1h"][steps], 0.0).astype(np.float32)


def predict_matrix(booster: lgb.Booster, dyn: dict, city: City, steps: np.ndarray,
                   chunk: int = 1500) -> np.ndarray:
    """Predicted probability for every (step, segment). Shape (len(steps), S)."""
    S = len(city.segments)
    out = np.empty((len(steps), S), dtype=np.float32)
    for i in range(0, len(steps), chunk):
        st = steps[i:i + chunk]
        X = feature_frame(dyn, city, st)[FEATURES]
        out[i:i + len(st)] = booster.predict(X, num_threads=0).reshape(len(st), S)
    return out


def load_model(model_dir: Path = MODEL_DIR) -> tuple[lgb.Booster, dict]:
    model_dir = Path(model_dir)
    booster = lgb.Booster(model_file=str(model_dir / "lgbm.txt"))
    meta = json.loads((model_dir / "model_meta.json").read_text())
    return booster, meta
