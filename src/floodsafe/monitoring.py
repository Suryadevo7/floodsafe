"""Monitoring: PSI drift on rainfall features and gauge-outage alerts.

* Drift: Population Stability Index between the training-season distribution of
  gauge-level rainfall features and a comparison window (a later season, or the
  live API buffer). Rain is zero-inflated, so zero gets its own bin and the
  remaining bins are quantiles of the non-zero training values.
* Gauges: a gauge is *stale* if it has not reported for STALE_STEPS steps and
  *stuck* if the causal stuck-sensor rule fires on its latest reading.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DEFAULT_SPLIT, MODEL_DIR, REPORT_DIR, STEP_MIN
from .features import City, _rolling_sum, clean_gauges, gauge_matrix

STALE_STEPS = 4                  # 1 hour without a reading -> alert
PSI_BINS = 10
DRIFT_FEATURES = {"rain_15m": 1, "rain_1h": 4, "rain_3h": 12, "rain_6h": 24, "rain_24h": 96}


def psi_status(v: float) -> str:
    return "stable" if v < 0.1 else ("moderate" if v < 0.25 else "major")


def make_edges(reference: np.ndarray, bins: int = PSI_BINS) -> list[float]:
    ref = reference[np.isfinite(reference)]
    nz = ref[ref > 0]
    inner = np.unique(np.quantile(nz, np.linspace(0, 1, bins + 1)[1:-1])) if len(nz) else np.array([])
    return [0.0] + inner.tolist()          # bins: ==0 | (0, q1] | ... | (q_last, inf)


def histogram(x: np.ndarray, edges: list[float]) -> np.ndarray:
    x = x[np.isfinite(x)]
    zero = (x <= 0).sum()
    rest = np.histogram(x[x > 0], bins=np.r_[1e-12, edges[1:], np.inf])[0] if len(edges) > 1 else [(x > 0).sum()]
    return np.r_[zero, rest].astype(float)


def psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray, eps: float = 1e-4) -> float:
    p = np.maximum(ref_counts / max(ref_counts.sum(), 1), eps)
    q = np.maximum(cur_counts / max(cur_counts.sum(), 1), eps)
    return float(np.sum((q - p) * np.log(q / p)))


def psi(reference: np.ndarray, current: np.ndarray, bins: int = PSI_BINS) -> float:
    edges = make_edges(reference, bins)
    return psi_from_counts(histogram(reference, edges), histogram(current, edges))


def gauge_rain_features(G: np.ndarray) -> dict[str, np.ndarray]:
    """Gauge-level rolling rainfall (cleaned, NaN treated as 0 in sums, then masked)."""
    Gc, _ = clean_gauges(G)
    avail = ~np.isnan(Gc)
    X = np.nan_to_num(Gc)
    out = {}
    for name, w in DRIFT_FEATURES.items():
        v = _rolling_sum(X, w)
        out[name] = np.where(avail, v, np.nan).ravel()
    return out


def build_reference(data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR, seasons=DEFAULT_SPLIT.train) -> dict:
    city = City.load(data_dir)
    rain = pd.read_parquet(Path(data_dir) / "observed/rainfall.parquet")
    feats = {k: [] for k in DRIFT_FEATURES}
    for s in seasons:
        G, _ = gauge_matrix(rain, s, city.gauge_ids)
        for k, v in gauge_rain_features(G).items():
            feats[k].append(v)
    ref = {}
    for k, parts in feats.items():
        v = np.concatenate(parts)
        edges = make_edges(v)
        ref[k] = {"edges": edges, "counts": histogram(v, edges).tolist()}
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    (Path(model_dir) / "drift_reference.json").write_text(json.dumps(ref, indent=2))
    return ref


def drift_against_reference(ref: dict, G: np.ndarray) -> dict:
    cur = gauge_rain_features(G)
    out = {}
    for k, r in ref.items():
        v = psi_from_counts(np.array(r["counts"]), histogram(cur[k], r["edges"]))
        out[k] = {"psi": round(v, 4), "status": psi_status(v)}
    return out


def gauge_status(G_window: np.ndarray, gauge_ids: list[str], stale_steps: int = STALE_STEPS) -> dict:
    """Alerts for the latest step of a gauge window (T x n_gauges)."""
    T = G_window.shape[0]
    avail = ~np.isnan(G_window)
    since = np.full(len(gauge_ids), T, dtype=int)
    for g in range(len(gauge_ids)):
        idx = np.flatnonzero(avail[:, g])
        if len(idx):
            since[g] = T - 1 - idx[-1]
    _, stuck = clean_gauges(G_window)
    alerts = []
    for g, gid in enumerate(gauge_ids):
        if since[g] >= stale_steps:
            alerts.append({"gauge_id": gid, "type": "stale",
                           "minutes_since_last_reading": int(since[g] * STEP_MIN),
                           "message": f"{gid} has not reported for {since[g] * STEP_MIN} min"})
        elif stuck[-1, g]:
            alerts.append({"gauge_id": gid, "type": "stuck",
                           "message": f"{gid} reading looks stuck at {G_window[-1, g]} mm"})
    return {"reporting": int(avail[-1].sum()), "total": len(gauge_ids), "alerts": alerts}


def replay_gauge_alerts(G: np.ndarray, gauge_ids: list[str]) -> pd.DataFrame:
    """Replay the alert rules over a full season (vectorised) -> one row per alert episode."""
    T, n = G.shape
    avail = ~np.isnan(G)
    _, stuck = clean_gauges(G)
    rows = []
    for g in range(n):
        gap = np.zeros(T, dtype=int)
        for t in range(T):
            gap[t] = 0 if avail[t, g] else (gap[t - 1] + 1 if t else 1)
        for kind, flag in (("stale", gap >= STALE_STEPS), ("stuck", stuck[:, g])):
            d = np.diff(np.r_[0, flag.astype(int), 0])
            for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                rows.append({"gauge_id": gauge_ids[g], "type": kind, "start_step": int(s), "alert_steps": int(e - s)})
    return pd.DataFrame(rows, columns=["gauge_id", "type", "start_step", "alert_steps"])


def run(data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR, report_dir: Path = REPORT_DIR, verbose=True) -> dict:
    data_dir, report_dir = Path(data_dir), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    ref = build_reference(data_dir, model_dir)
    city = City.load(data_dir)
    rain = pd.read_parquet(data_dir / "observed/rainfall.parquet")
    report = {"reference_seasons": list(DEFAULT_SPLIT.train), "drift": {}, "gauge_alerts": {}}
    for s in list(DEFAULT_SPLIT.valid) + list(DEFAULT_SPLIT.test):
        G, _ = gauge_matrix(rain, s, city.gauge_ids)
        report["drift"][str(s)] = drift_against_reference(ref, G)
        al = replay_gauge_alerts(G, city.gauge_ids)
        report["gauge_alerts"][str(s)] = {
            "stale_episodes": int((al.type == "stale").sum()), "stuck_episodes": int((al.type == "stuck").sum()),
            "stale_hours": float(al.loc[al.type == "stale", "alert_steps"].sum() * STEP_MIN / 60),
            "per_gauge": al.groupby(["gauge_id", "type"]).size().unstack(fill_value=0).to_dict(orient="index"),
        }
    # detection quality against the injected faults (ground truth used only for this check)
    faults = pd.read_parquet(data_dir / "ground_truth/sensor_faults.parquet")
    report["injected_faults"] = faults.groupby(["season", "fault"]).size().unstack(fill_value=0).to_dict(orient="index")
    (report_dir / "monitoring.json").write_text(json.dumps(report, indent=2, default=str))
    if verbose:
        rows = [{"season": s, "feature": k, **v} for s, d in report["drift"].items() for k, v in d.items()]
        print("PSI vs training season", report["reference_seasons"])
        print(pd.DataFrame(rows).pivot(index="feature", columns="season", values="psi").round(3).to_string())
        for s, a in report["gauge_alerts"].items():
            print(f"season {s}: stale alert episodes={a['stale_episodes']} ({a['stale_hours']:.0f} gauge-hours), "
                  f"stuck alert episodes={a['stuck_episodes']}")
        print("injected faults:", report["injected_faults"])
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    a = ap.parse_args()
    run(a.data)


if __name__ == "__main__":
    main()
