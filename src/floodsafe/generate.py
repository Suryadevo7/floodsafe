"""Synthetic city + monsoon rainfall + hidden waterlogging physics.

Everything is driven by ``SimConfig.seed`` through independent child RNG streams.
The system clock is never read: timestamps are derived from the season year and
the 15-minute step index.

Outputs (under ``out_dir``):
    city/nodes.parquet          intersections (x, y, lat, lon, elevation)
    city/segments.parquet       road segments with static attributes
    city/gauges.parquet         rain gauge locations
    observed/rainfall.parquet   what gauges reported (with outages + stuck sensors)
    ground_truth/flood.parquet  (season, step, segment_id) rows where water > threshold
    ground_truth/rain_true.parquet  true gauge rainfall (before sensor faults)
    ground_truth/sensor_faults.parquet  injected fault log
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from .config import DATA_DIR, DEFAULT_SIM, STEP_MIN, SimConfig

STREAMS = ["network", "elevation", "attrs", "gauges", "weather", "physics", "faults"]


def _rngs(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(s) for name, s in zip(STREAMS, children)}


def season_timestamps(season: int, cfg: SimConfig) -> pd.DatetimeIndex:
    start = pd.Timestamp(f"{season}-{cfg.season_start}")
    n = cfg.season_days * 24 * 60 // STEP_MIN
    return pd.date_range(start, periods=n, freq=f"{STEP_MIN}min")


# --------------------------------------------------------------------------- city
def _elevation_field(x: np.ndarray, y: np.ndarray, W: float, H: float, rng: np.random.Generator):
    """Smooth terrain: a river valley, a few hills, a few local bowls."""
    river_y = H * 0.38 + 0.09 * H * np.sin(x / (W / 3.1))
    d_river = np.abs(y - river_y)
    z = 3.0 + 0.0045 * d_river
    for _ in range(5):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        amp, sig = rng.uniform(8, 25), rng.uniform(0.08, 0.2) * W
        z += amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sig**2))
    for _ in range(8):  # local depressions (old tanks / filled lakes)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        amp, sig = rng.uniform(2, 5), rng.uniform(250, 500)
        z -= amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sig**2))
    z += rng.normal(0, 0.4, size=z.shape)
    return np.maximum(z, 0.5), river_y


def build_city(cfg: SimConfig, rngs: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rn, re, ra, rg = rngs["network"], rngs["elevation"], rngs["attrs"], rngs["gauges"]
    W, H = (cfg.grid_w - 1) * cfg.cell_m, (cfg.grid_h - 1) * cfg.cell_m

    # nodes: jittered grid
    ii, jj = np.meshgrid(np.arange(cfg.grid_w), np.arange(cfg.grid_h), indexing="xy")
    ii, jj = ii.ravel(), jj.ravel()
    x = ii * cfg.cell_m + rn.normal(0, cfg.cell_m * 0.12, ii.size)
    y = jj * cfg.cell_m + rn.normal(0, cfg.cell_m * 0.12, jj.size)
    node_id = np.arange(ii.size)
    z, _ = _elevation_field(x, y, W, H, re)
    nodes = pd.DataFrame({"node_id": node_id, "gx": ii, "gy": jj, "x": x, "y": y, "elevation": z})

    # edges: grid edges, minus a few random drops (keeping the graph connected)
    def nid(i, j):
        return j * cfg.grid_w + i

    edges = []
    for j in range(cfg.grid_h):
        for i in range(cfg.grid_w):
            if i + 1 < cfg.grid_w:
                edges.append((nid(i, j), nid(i + 1, j), "h", i, j))
            if j + 1 < cfg.grid_h:
                edges.append((nid(i, j), nid(i, j + 1), "v", i, j))
    order = rn.permutation(len(edges))
    n_drop = int(cfg.drop_frac * len(edges))
    G = nx.Graph()
    G.add_nodes_from(node_id)
    G.add_edges_from((e[0], e[1]) for e in edges)
    dropped = set()
    for k in order:
        if len(dropped) >= n_drop:
            break
        u, v = edges[k][0], edges[k][1]
        G.remove_edge(u, v)
        if nx.has_path(G, u, v):
            dropped.add(k)
        else:
            G.add_edge(u, v)
    edges = [e for k, e in enumerate(edges) if k not in dropped]

    u = np.array([e[0] for e in edges])
    v = np.array([e[1] for e in edges])
    orient = np.array([e[2] for e in edges])
    gi = np.array([e[3] for e in edges])
    gj = np.array([e[4] for e in edges])
    mx, my = (x[u] + x[v]) / 2, (y[u] + y[v]) / 2
    length = np.hypot(x[u] - x[v], y[u] - y[v])
    elev = (z[u] + z[v]) / 2
    slope = np.abs(z[u] - z[v]) / length

    # road hierarchy: every 6th line is an arterial, every 3rd a collector
    line = np.where(orient == "h", gj, gi)
    road_type = np.where(line % 6 == 0, "arterial", np.where(line % 3 == 0, "collector", "local"))

    # zones: 5 x 2 blocks of the bounding box (or fewer for small test cities)
    zc = 5 if cfg.n_zones >= 5 else cfg.n_zones
    zr = max(1, cfg.n_zones // zc)
    zone = (np.minimum((mx / (W + 1e-9) * zc).astype(int), zc - 1)
            + zc * np.minimum((my / (H + 1e-9) * zr).astype(int), zr - 1))
    zone_quality = ra.uniform(0.6, 1.3, size=cfg.n_zones)   # old vs new drainage

    # water bodies: river centreline + lakes
    river_y = H * 0.38 + 0.09 * H * np.sin(mx / (W / 3.1))
    lakes = np.column_stack([ra.uniform(0, W, 3), ra.uniform(0, H, 3)])
    d_lake = np.min(np.hypot(mx[:, None] - lakes[:, 0], my[:, None] - lakes[:, 1]), axis=1)
    near_water = (np.abs(my - river_y) < 300) | (d_lake < 350)

    # underpasses: mostly arterials/collectors, ~3% of segments
    p_up = np.where(road_type == "arterial", 0.10, np.where(road_type == "collector", 0.04, 0.008))
    is_underpass = ra.random(len(u)) < p_up

    base_cap = np.select([road_type == "arterial", road_type == "collector"], [46.0, 38.0], 30.0)
    drain = base_cap * zone_quality[zone] * ra.lognormal(0, 0.25, len(u))
    drain = np.where(is_underpass, drain * 1.15, drain)   # underpasses get pumps, still overwhelmed
    drain = np.clip(drain, 8, 80)

    segs = pd.DataFrame({
        "segment_id": np.arange(len(u)), "u": u, "v": v,
        "x": mx, "y": my, "length_m": length, "elevation": elev, "slope": slope,
        "drain_capacity_mmhr": drain, "road_type": road_type, "zone": zone,
        "is_underpass": is_underpass, "near_water": near_water,
    })
    # effective surface elevation: underpasses sit ~5 m below the road grade
    segs["elevation"] = np.where(is_underpass, np.maximum(segs["elevation"] - 5.0, 0.2), segs["elevation"])

    # gauges: spread over the city (jittered stratified placement)
    n = cfg.n_gauges
    gcols = int(np.ceil(np.sqrt(n * W / H)))
    grows = int(np.ceil(n / gcols))
    cells = rg.permutation(gcols * grows)[:n]
    gx = (cells % gcols + rg.uniform(0.2, 0.8, n)) * W / gcols
    gy = (cells // gcols + rg.uniform(0.2, 0.8, n)) * H / grows
    gauges = pd.DataFrame({"gauge_id": [f"G{k:02d}" for k in range(n)], "x": gx, "y": gy})

    for df in (nodes, segs, gauges):
        df["lat"] = cfg.origin_lat + df["y"] / 111_320.0
        df["lon"] = cfg.origin_lon + df["x"] / (111_320.0 * np.cos(np.radians(cfg.origin_lat)))
    return nodes, segs, gauges


def segment_adjacency(segs: pd.DataFrame) -> sparse.csr_matrix:
    """S x S symmetric adjacency: segments sharing an intersection."""
    S = len(segs)
    inc = sparse.csr_matrix(
        (np.ones(2 * S), (np.r_[segs["segment_id"], segs["segment_id"]], np.r_[segs["u"], segs["v"]])),
        shape=(S, int(max(segs["u"].max(), segs["v"].max())) + 1),
    )
    A = (inc @ inc.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A


def upstream_matrix(segs: pd.DataFrame, A: sparse.csr_matrix, min_drop: float = 0.1) -> sparse.csr_matrix:
    """U[s, j] = 1 if neighbour j is higher than s (water flows j -> s)."""
    elev = segs["elevation"].to_numpy()
    A = A.tocoo()
    keep = elev[A.col] > elev[A.row] + min_drop
    return sparse.csr_matrix((np.ones(keep.sum()), (A.row[keep], A.col[keep])), shape=A.shape)


# ------------------------------------------------------------------------ weather
def _storm_catalog(n_steps: int, W: float, H: float, rng: np.random.Generator) -> list[dict]:
    """Monsoon active/break spells -> storm arrivals -> storm parameters."""
    steps_per_day = 96
    n_days = n_steps // steps_per_day
    active = np.zeros(n_days, dtype=bool)
    d, state = 0, rng.random() < 0.6
    while d < n_days:
        span = rng.integers(5, 16) if state else rng.integers(3, 13)
        active[d:d + span] = state
        d += span
        state = not state

    storms = []
    for day in range(n_days):
        lam = 1.3 if active[day] else 0.12
        for _ in range(rng.poisson(lam)):
            # afternoon / evening convection is more likely
            hour = rng.choice(24, p=_diurnal())
            start = day * steps_per_day + hour * 4 + rng.integers(0, 4)
            cloudburst = rng.random() < 0.05
            if cloudburst:
                peak = rng.uniform(90, 160)            # mm/h
                dur = int(rng.integers(2, 7))          # 30-90 min
                sigma = rng.uniform(900, 1800)          # m
            else:
                peak = 6 + rng.gamma(2.0, 11.0)
                dur = int(rng.integers(4, 28))         # 1-7 h
                sigma = rng.uniform(2500, 7000)
            ang = rng.uniform(0, 2 * np.pi)
            speed = rng.uniform(1500, 6000) / 4        # m per step
            storms.append(dict(
                start=int(start), dur=dur, peak=peak, sigma=sigma, cloudburst=cloudburst,
                cx=rng.uniform(-0.2 * W, 1.2 * W), cy=rng.uniform(-0.2 * H, 1.2 * H),
                vx=speed * np.cos(ang), vy=speed * np.sin(ang),
                burst=rng.lognormal(0, 0.45, dur), shape=rng.uniform(1.0, 2.0),
            ))
    return storms, active


def _diurnal() -> np.ndarray:
    h = np.arange(24)
    w = 1.0 + 1.6 * np.exp(-((h - 17) ** 2) / (2 * 3.5**2)) + 0.4 * np.exp(-((h - 4) ** 2) / 8)
    return w / w.sum()


def rain_field(points_xy: np.ndarray, storms: list[dict], active: np.ndarray, n_steps: int,
               rng: np.random.Generator) -> np.ndarray:
    """True rainfall (mm per 15 min) at each point for every step. Shape (T, P)."""
    P = len(points_xy)
    R = np.zeros((n_steps, P), dtype=np.float32)
    px, py = points_xy[:, 0], points_xy[:, 1]
    for s in storms:
        k = np.arange(s["dur"])
        t = s["start"] + k
        ok = t < n_steps
        k, t = k[ok], t[ok]
        if len(t) == 0:
            continue
        u = (k + 0.5) / s["dur"]
        prof = np.sin(np.pi * u) ** s["shape"] * s["burst"][k]
        cx = s["cx"] + s["vx"] * k
        cy = s["cy"] + s["vy"] * k
        d2 = (px[None, :] - cx[:, None]) ** 2 + (py[None, :] - cy[:, None]) ** 2
        R[t] += (s["peak"] / 4.0 * prof[:, None] * np.exp(-d2 / (2 * s["sigma"] ** 2))).astype(np.float32)
    # widespread light monsoon drizzle on active days
    drizzle_on = np.repeat(active, 96)[:n_steps] & (rng.random(n_steps) < 0.22)
    level = rng.gamma(1.2, 0.35, n_steps) * drizzle_on      # mm / 15 min
    R += (level[:, None] * rng.lognormal(0, 0.3, (n_steps, P))).astype(np.float32)
    R[R < 0.05] = 0.0
    return R


# ------------------------------------------------------------------------ physics
def simulate_flooding(segs: pd.DataFrame, R_seg: np.ndarray, U: sparse.csr_matrix,
                      A: sparse.csr_matrix, rng: np.random.Generator) -> np.ndarray:
    """Hidden bucket model. Returns boolean (T, S) flooded matrix.

    Each step a segment receives local runoff + runoff from higher neighbours,
    amplified in low-lying areas and underpasses, and loses water through its
    drain. Soil saturation from the last 24 h raises the runoff coefficient;
    segments near water bodies drain at half capacity after sustained rain
    (backflow). Water above a per-segment depth threshold = waterlogged.
    """
    T, S = R_seg.shape
    elev = segs["elevation"].to_numpy()
    deg = np.asarray(A.sum(axis=1)).ravel()
    nb_mean = np.asarray(A @ elev).ravel() / np.maximum(deg, 1)
    depression = np.maximum(0.0, nb_mean - elev)
    rel = elev - np.percentile(elev, 2)
    amp = (1.0 + 1.6 * np.exp(-np.maximum(rel, 0) / 5.0) + 0.25 * depression
           + 1.8 * segs["is_underpass"].to_numpy())
    drain = segs["drain_capacity_mmhr"].to_numpy() / 4.0
    near_water = segs["near_water"].to_numpy()
    thresh = 60.0 * rng.lognormal(0, 0.2, S)
    # runoff from each higher neighbour j is split among j's lower neighbours
    n_lower = np.asarray(U.sum(axis=0)).ravel()
    Uw = U.multiply(0.5 / np.maximum(n_lower, 1)[None, :]).tocsr()

    cs = np.vstack([np.zeros((1, S), np.float32), np.cumsum(R_seg, axis=0, dtype=np.float64)])
    Wt = np.zeros(S)
    flooded = np.zeros((T, S), dtype=bool)
    for t in range(T):
        r24 = cs[t + 1] - cs[max(0, t + 1 - 96)]
        r6 = cs[t + 1] - cs[max(0, t + 1 - 24)]
        sat = r24 / (r24 + 60.0)
        c = 0.45 + 0.45 * sat
        local = c * R_seg[t]
        upstream = Uw @ local
        inflow = amp * (local + upstream) * rng.lognormal(0, 0.3, S)
        cap = np.where(near_water & (r6 > 50.0), 0.5 * drain, drain)
        Wt = np.clip(Wt + inflow - cap, 0.0, 400.0)
        flooded[t] = Wt > thresh
    return flooded


# ------------------------------------------------------------------- sensor faults
def inject_faults(R_true: np.ndarray, rng: np.random.Generator, season: int) -> tuple[np.ndarray, list]:
    T, G = R_true.shape
    obs = R_true.astype(np.float64).copy()
    log = []
    for g in range(G):
        for _ in range(rng.poisson(3)):                      # outages: 1 h - 48 h
            s = int(rng.integers(0, T)); n = int(rng.integers(4, 193))
            obs[s:s + n, g] = np.nan
            log.append((season, g, "missing", s, min(T, s + n)))
        for _ in range(rng.poisson(1.2)):                    # stuck sensor: 2 h - 24 h
            s = int(rng.integers(1, T)); n = int(rng.integers(8, 97))
            obs[s:s + n, g] = obs[s - 1, g] if not np.isnan(obs[s - 1, g]) else 0.0
            log.append((season, g, "stuck", s, min(T, s + n)))
        drop = rng.random(T) < 0.005                         # random packet loss
        obs[drop, g] = np.nan
    return np.round(obs, 2), log


# --------------------------------------------------------------------------- main
def generate(cfg: SimConfig = DEFAULT_SIM, out_dir: Path = DATA_DIR, verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    for sub in ("city", "observed", "ground_truth"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    rngs = _rngs(cfg.seed)
    nodes, segs, gauges = build_city(cfg, rngs)
    A = segment_adjacency(segs)
    U = upstream_matrix(segs, A)
    W, H = (cfg.grid_w - 1) * cfg.cell_m, (cfg.grid_h - 1) * cfg.cell_m

    obs_frames, true_frames, flood_frames, faults = [], [], [], []
    summary = {"seasons": {}}
    for season in cfg.seasons:
        ts = season_timestamps(season, cfg)
        T = len(ts)
        storms, active = _storm_catalog(T, W, H, rngs["weather"])
        pts = np.vstack([gauges[["x", "y"]].to_numpy(), segs[["x", "y"]].to_numpy()])
        R = rain_field(pts, storms, active, T, rngs["weather"])
        Rg, Rs = R[:, : len(gauges)], R[:, len(gauges):]
        flooded = simulate_flooding(segs, Rs, U, A, rngs["physics"])
        obs, flog = inject_faults(Rg, rngs["faults"], season)
        faults += flog

        tt, gg = np.meshgrid(np.arange(T), np.arange(len(gauges)), indexing="ij")
        base = pd.DataFrame({"season": season, "step": tt.ravel(), "timestamp": np.repeat(ts, len(gauges)),
                             "gauge_id": gauges["gauge_id"].to_numpy()[gg.ravel()]})
        obs_frames.append(base.assign(rain_mm=obs.ravel()))
        true_frames.append(base.assign(rain_mm=np.round(Rg.astype(np.float64).ravel(), 2)))
        ft, fs = np.nonzero(flooded)
        flood_frames.append(pd.DataFrame({"season": season, "step": ft.astype(np.int32),
                                          "timestamp": ts[ft], "segment_id": fs.astype(np.int32)}))
        summary["seasons"][season] = {
            "steps": T, "storms": len(storms), "cloudbursts": int(sum(s["cloudburst"] for s in storms)),
            "active_days": int(active.sum()),
            "mean_season_rain_mm": round(float(Rg.sum(axis=0).mean()), 1),
            "max_15min_mm": round(float(Rg.max()), 1),
            "flooded_segment_steps": int(flooded.sum()),
            "flooded_frac": round(float(flooded.mean()), 5),
            "segments_ever_flooded": int(flooded.any(axis=0).sum()),
            "missing_readings_frac": round(float(np.isnan(obs).mean()), 4),
        }
        if verbose:
            print(f"season {season}: {summary['seasons'][season]}")

    nodes.to_parquet(out_dir / "city/nodes.parquet", index=False)
    segs.to_parquet(out_dir / "city/segments.parquet", index=False)
    gauges.to_parquet(out_dir / "city/gauges.parquet", index=False)
    pd.concat(obs_frames).to_parquet(out_dir / "observed/rainfall.parquet", index=False)
    pd.concat(true_frames).to_parquet(out_dir / "ground_truth/rain_true.parquet", index=False)
    pd.concat(flood_frames).to_parquet(out_dir / "ground_truth/flood.parquet", index=False)
    pd.DataFrame(faults, columns=["season", "gauge_idx", "fault", "start_step", "end_step"]).to_parquet(
        out_dir / "ground_truth/sensor_faults.parquet", index=False)
    summary.update(n_segments=len(segs), n_nodes=len(nodes), n_gauges=len(gauges),
                   n_underpasses=int(segs["is_underpass"].sum()),
                   n_near_water=int(segs["near_water"].sum()), config=asdict(cfg))
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=DEFAULT_SIM.seed)
    args = ap.parse_args()
    cfg = SimConfig(seed=args.seed)
    s = generate(cfg, args.out)
    print(f"segments={s['n_segments']} nodes={s['n_nodes']} gauges={s['n_gauges']} "
          f"underpasses={s['n_underpasses']} near_water={s['n_near_water']}")
    from .store import build_duckdb
    build_duckdb(args.out)


if __name__ == "__main__":
    main()
