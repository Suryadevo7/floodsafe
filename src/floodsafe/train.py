"""Train LightGBM on the train season, tune thresholds on the validation season."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import DATA_DIR, MODEL_DIR, TARGET_RECALL, DEFAULT_SPLIT
from .features import FEATURES, City, feature_frame, load_season
from .metrics import binary_metrics, threshold_for_recall
from .model import baseline_score, predict_matrix
from .split import season_split

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              metric="average_precision", verbose=-1, seed=42, num_threads=0, deterministic=True,
              force_row_wise=True)


def sample_rows(y: np.ndarray, neg_frac: float, rng: np.random.Generator):
    """Keep every positive and a fraction of negatives; weights undo the sampling."""
    keep = y | (rng.random(y.shape) < neg_frac)
    steps, segs = np.nonzero(keep)
    w = np.where(y[steps, segs], 1.0, 1.0 / neg_frac)
    return steps, segs, w


def rows_frame(dyn, city, steps, segs):
    uniq, inv = np.unique(steps, return_inverse=True)
    full = feature_frame(dyn, city, uniq)
    S = len(city.segments)
    return full.iloc[inv * S + segs].reset_index(drop=True)


def train(data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR, split_cfg=DEFAULT_SPLIT,
          neg_frac: float = 0.10, rounds: int = 1000, target_recall: float = TARGET_RECALL,
          verbose: bool = True) -> dict:
    t0 = time.time()
    data_dir, model_dir = Path(data_dir), Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    city = City.load(data_dir)
    rain = pd.read_parquet(data_dir / "observed/rainfall.parquet")
    flood = pd.read_parquet(data_dir / "ground_truth/flood.parquet")
    split = season_split(sorted(rain["season"].unique().tolist()), split_cfg)
    rng = np.random.default_rng(42)

    def build(seasons):
        X, Y, W = [], [], []
        for s in seasons:
            dyn, y, valid, _, _ = load_season(data_dir, s, city, rain, flood)
            st, sg, w = sample_rows(y, neg_frac, rng)
            X.append(rows_frame(dyn, city, valid[st], sg)[FEATURES]); Y.append(y[st, sg]); W.append(w)
        return pd.concat(X, ignore_index=True), np.concatenate(Y), np.concatenate(W)

    Xtr, ytr, wtr = build(split["train"])
    Xva, yva, wva = build(split["valid"])
    if verbose:
        print(f"train rows={len(Xtr):,} (pos={ytr.sum():,})  valid-sample rows={len(Xva):,} (pos={yva.sum():,})")
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, weight=wva, reference=dtr)
    booster = lgb.train(PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva], valid_names=["valid"],
                        callbacks=[lgb.early_stopping(50, verbose=False),
                                   lgb.log_evaluation(100 if verbose else 0)])
    del Xtr, Xva

    # threshold selection on the FULL validation season (true class balance)
    vs = split["valid"][0]
    dyn, y, valid, _, _ = load_season(data_dir, vs, city, rain, flood)
    P = predict_matrix(booster, dyn, city, valid)
    thr = threshold_for_recall(y, P, target_recall)
    thr_by_recall = {str(r): threshold_for_recall(y, P, r) for r in (0.70, 0.80, 0.90, 0.95)}
    B = baseline_score(dyn, city, valid)
    grid = np.round(np.arange(0.5, 60.01, 0.5), 2)
    best_x, best_f2 = None, -1.0
    for x in grid:
        f2 = binary_metrics(y, B > x)["f2"]
        if f2 > best_f2:
            best_x, best_f2 = float(x), f2
    val_model = binary_metrics(y, P >= thr, P)
    val_base = binary_metrics(y, B > best_x, B)

    imp = dict(zip(FEATURES, booster.feature_importance("gain").round(1).tolist()))
    booster.save_model(str(model_dir / "lgbm.txt"))
    meta = {
        "features": FEATURES, "threshold": thr, "target_recall": target_recall,
        "thresholds_by_valid_recall": thr_by_recall,
        "baseline_rain_1h_mm": best_x, "baseline_elev_pct": 0.20,
        "best_iteration": booster.best_iteration, "split": split, "neg_frac": neg_frac,
        "params": PARAMS, "valid_metrics": {"lightgbm": val_model, "baseline": val_base},
        "feature_importance_gain": dict(sorted(imp.items(), key=lambda kv: -kv[1])),
        "train_seconds": round(time.time() - t0, 1),
    }
    (model_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"best_iteration={booster.best_iteration} threshold={thr:.4f} baseline X={best_x} mm")
        print(f"valid lightgbm: P={val_model['precision']:.3f} R={val_model['recall']:.3f} PR-AUC={val_model['pr_auc']:.3f}")
        print(f"valid baseline: P={val_base['precision']:.3f} R={val_base['recall']:.3f} PR-AUC={val_base['pr_auc']:.3f}")
        print("top features:", list(meta["feature_importance_gain"])[:8])
        print(f"done in {meta['train_seconds']}s")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--models", type=Path, default=MODEL_DIR)
    a = ap.parse_args()
    train(a.data, a.models)


if __name__ == "__main__":
    main()
