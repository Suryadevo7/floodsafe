"""Feature engineering shared by training, evaluation and live serving.

All dynamic features at step t are computed only from gauge readings at steps
<= t (causal). The same functions run on a full season (batch) and on the API's
rolling 24 h buffer (online), so training and serving cannot drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .config import HORIZON_STEPS
from .generate import segment_adjacency, upstream_matrix

ROAD_CODE = {"local": 0, "collector": 1, "arterial": 2}

STATIC_FEATURES = [
    "elevation", "elev_pct", "rel_elev_neighbors", "slope", "drain_capacity_mmhr",
    "is_underpass", "near_water", "road_type_code", "length_m", "n_upstream",
]
DYNAMIC_FEATURES = [
    "rain_15m", "rain_1h", "rain_3h", "rain_6h", "peak_15m_1h", "rain_trend_1h",
    "soil_saturation", "rain1h_over_drain", "rain3h_over_drain",
    "upstream_rain_1h", "upstream_rain_3h", "gauges_available", "nearest_gauge_km",
]
FEATURES = STATIC_FEATURES + DYNAMIC_FEATURES
RAIN_FEATURES = ["rain_15m", "rain_1h", "rain_3h", "rain_6h", "soil_saturation"]  # for drift checks

STUCK_STEPS = 8          # identical non-zero value for 2 h => stuck
ZERO_STUCK_STEPS = 4     # reporting 0 for 1 h while neighbours report heavy rain => stuck
IDW_POWER = 2.0


@dataclass
class City:
    segments: pd.DataFrame
    gauges: pd.DataFrame
    weights: np.ndarray            # (S, G) IDW weights
    dist_km: np.ndarray            # (S, G)
    upstream: sparse.csr_matrix    # (S, S), U[s, j] = 1 if j drains into s
    adjacency: sparse.csr_matrix
    static: pd.DataFrame           # (S, len(STATIC_FEATURES))

    @property
    def gauge_ids(self) -> list[str]:
        return self.gauges["gauge_id"].tolist()

    @classmethod
    def load(cls, data_dir: Path) -> "City":
        data_dir = Path(data_dir)
        segs = pd.read_parquet(data_dir / "city/segments.parquet")
        gauges = pd.read_parquet(data_dir / "city/gauges.parquet")
        return cls.from_frames(segs, gauges)

    @classmethod
    def from_frames(cls, segs: pd.DataFrame, gauges: pd.DataFrame) -> "City":
        d = np.hypot(segs["x"].to_numpy()[:, None] - gauges["x"].to_numpy()[None, :],
                     segs["y"].to_numpy()[:, None] - gauges["y"].to_numpy()[None, :])
        w = 1.0 / np.maximum(d, 100.0) ** IDW_POWER
        A = segment_adjacency(segs)
        U = upstream_matrix(segs, A)
        elev = segs["elevation"].to_numpy()
        deg = np.asarray(A.sum(axis=1)).ravel()
        static = pd.DataFrame({
            "elevation": elev,
            "elev_pct": pd.Series(elev).rank(pct=True).to_numpy(),
            "rel_elev_neighbors": elev - np.asarray(A @ elev).ravel() / np.maximum(deg, 1),
            "slope": segs["slope"].to_numpy(),
            "drain_capacity_mmhr": segs["drain_capacity_mmhr"].to_numpy(),
            "is_underpass": segs["is_underpass"].astype(int).to_numpy(),
            "near_water": segs["near_water"].astype(int).to_numpy(),
            "road_type_code": segs["road_type"].map(ROAD_CODE).to_numpy(),
            "length_m": segs["length_m"].to_numpy(),
            "n_upstream": np.asarray(U.sum(axis=1)).ravel(),
        })
        return cls(segs, gauges, w, d / 1000.0, U, A, static)


# ------------------------------------------------------------------ gauge cleaning
def clean_gauges(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causally flag stuck sensors and return (cleaned readings, stuck mask).

    A reading at step t is treated as missing if
      * the gauge has repeated the same non-zero value for STUCK_STEPS steps
        ending at t, or
      * it has reported exactly 0 for ZERO_STUCK_STEPS steps ending at t while the
        other gauges averaged > 1.5 mm / 15 min over the same steps.
    Only readings at steps <= t are consulted.
    """
    G = np.asarray(G, dtype=np.float64)
    T, n = G.shape
    stuck = np.zeros_like(G, dtype=bool)
    if T >= STUCK_STEPS:
        same = np.ones((T - STUCK_STEPS + 1, n), dtype=bool)
        ref = G[STUCK_STEPS - 1:]
        for k in range(1, STUCK_STEPS):
            same &= G[STUCK_STEPS - 1 - k:T - k] == ref
        stuck[STUCK_STEPS - 1:] |= same & (ref > 0)
    if T >= ZERO_STUCK_STEPS and n > 1:
        tot = np.nansum(G, axis=1, keepdims=True)
        cnt = np.sum(~np.isnan(G), axis=1, keepdims=True)
        others = (tot - np.nan_to_num(G)) / np.maximum(cnt - (~np.isnan(G)), 1)
        zero = (G == 0) & (others > 1.5)
        run = np.ones((T - ZERO_STUCK_STEPS + 1, n), dtype=bool)
        for k in range(ZERO_STUCK_STEPS):
            run &= zero[ZERO_STUCK_STEPS - 1 - k:T - k]
        stuck[ZERO_STUCK_STEPS - 1:] |= run
    out = G.copy()
    out[stuck] = np.nan
    return out, stuck


# --------------------------------------------------------------- feature building
def _rolling_sum(X: np.ndarray, w: int) -> np.ndarray:
    cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
    idx = np.arange(1, X.shape[0] + 1)
    return cs[idx] - cs[np.maximum(idx - w, 0)]


def _rolling_max(X: np.ndarray, w: int) -> np.ndarray:
    out = X.copy()
    for k in range(1, w):
        out[k:] = np.maximum(out[k:], X[:-k])
    return out


def interpolate_to_segments(Gc: np.ndarray, city: City) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IDW from available gauges. Returns (segment rain T x S, n available T, nearest km T x S)."""
    avail = ~np.isnan(Gc)
    num = np.nan_to_num(Gc) @ city.weights.T
    den = avail.astype(float) @ city.weights.T
    R = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    # nearest *available* gauge: walk gauges in distance order per segment
    order = np.argsort(city.dist_km, axis=1)
    d = np.full(R.shape, np.inf)
    for k in range(order.shape[1]):
        idx = order[:, k]
        dk = city.dist_km[np.arange(len(idx)), idx]
        d = np.where(np.isinf(d) & avail[:, idx], dk[None, :], d)
    d = np.where(np.isfinite(d), d, 99.0)
    return R, avail.sum(axis=1), d


def dynamic_features(G_raw: np.ndarray, city: City) -> dict[str, np.ndarray]:
    """Compute all dynamic features for every step of G_raw (T x n_gauges)."""
    Gc, _ = clean_gauges(G_raw)
    R, n_avail, nearest = interpolate_to_segments(Gc, city)
    r1 = _rolling_sum(R, 4)
    r3 = _rolling_sum(R, 12)
    r6 = _rolling_sum(R, 24)
    r24 = _rolling_sum(R, 96)
    prev1 = np.vstack([np.zeros((4, R.shape[1])), r1[:-4]]) if R.shape[0] > 4 else np.zeros_like(r1)
    drain = city.static["drain_capacity_mmhr"].to_numpy()[None, :]
    U = city.upstream
    f = {
        "rain_15m": R, "rain_1h": r1, "rain_3h": r3, "rain_6h": r6,
        "peak_15m_1h": _rolling_max(R, 4),
        "rain_trend_1h": r1 - prev1,
        "soil_saturation": r24 / (r24 + 50.0),
        "rain1h_over_drain": r1 / drain,
        "rain3h_over_drain": r3 / (3 * drain),
        "upstream_rain_1h": (U @ r1.T).T,
        "upstream_rain_3h": (U @ r3.T).T,
        "gauges_available": np.repeat(n_avail[:, None], R.shape[1], axis=1),
        "nearest_gauge_km": nearest,
    }
    return {k: np.asarray(v, dtype=np.float32) for k, v in f.items()}


def feature_frame(dyn: dict[str, np.ndarray], city: City, steps: np.ndarray | None = None) -> pd.DataFrame:
    """Long frame (rows = step x segment) for the selected steps."""
    T, S = next(iter(dyn.values())).shape
    steps = np.arange(T) if steps is None else np.asarray(steps)
    out = {"step": np.repeat(steps, S).astype(np.int32),
           "segment_id": np.tile(np.arange(S, dtype=np.int32), len(steps))}
    for c in STATIC_FEATURES:
        out[c] = np.tile(city.static[c].to_numpy(dtype=np.float32), len(steps))
    for c in DYNAMIC_FEATURES:
        out[c] = dyn[c][steps].ravel()
    return pd.DataFrame(out)


def latest_features(G_window: np.ndarray, city: City) -> pd.DataFrame:
    """Online: features for the last step of a rolling gauge window."""
    dyn = dynamic_features(G_window, city)
    T = G_window.shape[0]
    return feature_frame(dyn, city, np.array([T - 1]))


# ------------------------------------------------------------------- season I/O
def gauge_matrix(rain: pd.DataFrame, season: int, gauge_ids: list[str]) -> tuple[np.ndarray, pd.DatetimeIndex]:
    sub = rain[rain["season"] == season]
    wide = sub.pivot(index="step", columns="gauge_id", values="rain_mm").sort_index()
    ts = sub.drop_duplicates("step").set_index("step")["timestamp"].sort_index()
    return wide[gauge_ids].to_numpy(dtype=np.float64), pd.DatetimeIndex(ts.to_numpy())


def flood_matrix(flood: pd.DataFrame, season: int, T: int, S: int) -> np.ndarray:
    sub = flood[flood["season"] == season]
    M = np.zeros((T, S), dtype=bool)
    M[sub["step"].to_numpy(), sub["segment_id"].to_numpy()] = True
    return M


def make_labels(flooded: np.ndarray, horizon: int = HORIZON_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """y[t, s] = segment s is flooded at any step in (t, t + horizon].

    Returns (y, valid_steps). The last ``horizon`` steps of a season have an
    incomplete horizon and are excluded.
    """
    T = flooded.shape[0]
    cs = np.vstack([np.zeros((1, flooded.shape[1]), dtype=np.int32), np.cumsum(flooded, axis=0, dtype=np.int32)])
    valid = np.arange(T - horizon)
    y = (cs[valid + horizon + 1] - cs[valid + 1]) > 0
    return y, valid


def flood_onsets(flooded: np.ndarray, quiet_steps: int = 4) -> np.ndarray:
    """(step, segment) of event onsets: flooded now, dry for the previous ``quiet_steps``."""
    T, S = flooded.shape
    prev = np.zeros_like(flooded)
    for k in range(1, quiet_steps + 1):
        prev[k:] |= flooded[:-k]
    on = flooded & ~prev
    return np.argwhere(on)


def load_season(data_dir: Path, season: int, city: City, rain: pd.DataFrame | None = None,
                flood: pd.DataFrame | None = None):
    """Features + labels for one season. Ground truth is read only for labels."""
    data_dir = Path(data_dir)
    rain = pd.read_parquet(data_dir / "observed/rainfall.parquet") if rain is None else rain
    G, ts = gauge_matrix(rain, season, city.gauge_ids)
    dyn = dynamic_features(G, city)
    flood = pd.read_parquet(data_dir / "ground_truth/flood.parquet") if flood is None else flood
    flooded = flood_matrix(flood, season, len(ts), len(city.segments))
    y, valid = make_labels(flooded)
    return dyn, y, valid, flooded, ts
