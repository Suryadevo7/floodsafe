"""Compare flood-aware routes vs plain shortest paths on test-season storms.

For sampled storm moments t, random trips start at t. Each segment is checked
against the *ground-truth* flood state at the 15-minute step in which the
vehicle would actually be driving on it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DEFAULT_ROUTE, MODEL_DIR, REPORT_DIR, STEP_MIN
from .features import City, load_season
from .model import baseline_score, load_model, predict_matrix
from .routing import build_graph, safe_route, shortest_route


def trip_hits_flood(G, route, t0: int, flooded: np.ndarray) -> bool:
    tau = 0.0
    for a, b in zip(route.nodes[:-1], route.nodes[1:]):
        step = min(t0 + 1 + int(tau // STEP_MIN), flooded.shape[0] - 1)
        if flooded[step, G.edges[a, b]["segment_id"]]:
            return True
        tau += G.edges[a, b]["time_min"]
    return False


def storm_moments(flooded: np.ndarray, valid: np.ndarray, n: int, min_frac: float, rng) -> np.ndarray:
    """Steps where at least ``min_frac`` of segments flood within the next 2 h, >= 2 h apart."""
    future = np.array([flooded[t + 1:t + 9].any(axis=0).mean() for t in valid])
    cand = valid[future >= min_frac]
    rng.shuffle(cand)
    chosen = []
    for t in cand:
        if all(abs(t - c) >= 8 for c in chosen):
            chosen.append(t)
        if len(chosen) == n:
            break
    return np.sort(np.array(chosen, dtype=int))


def evaluate_routing(data_dir=DATA_DIR, model_dir=MODEL_DIR, report_dir=REPORT_DIR, n_moments=40,
                     trips_per_moment=50, min_frac=0.03, min_trip_m=2000.0, seed=0, verbose=True) -> dict:
    data_dir, report_dir = Path(data_dir), Path(report_dir)
    rng = np.random.default_rng(seed)
    booster, meta = load_model(model_dir)
    city = City.load(data_dir)
    nodes = pd.read_parquet(data_dir / "city/nodes.parquet")
    G = build_graph(city.segments)
    season = meta["split"]["test"][0]
    dyn, y, valid, flooded, ts = load_season(data_dir, season, city)
    moments = storm_moments(flooded, valid, n_moments, min_frac, rng)
    P = predict_matrix(booster, dyn, city, moments)
    Bal = (baseline_score(dyn, city, moments) > meta["baseline_rain_1h_mm"]).astype(float)
    xy = nodes[["x", "y"]].to_numpy()

    from .config import RouteConfig
    sweep_cfgs = [RouteConfig(penalty_min=DEFAULT_ROUTE.penalty_min, block_risk=b) for b in (0.2, 0.35, 0.5, 0.7, 0.9)]
    sweep = {c.block_risk: [] for c in sweep_cfgs}
    rows = []
    for i, t in enumerate(moments):
        for _ in range(trips_per_moment):
            while True:
                a, b = rng.choice(len(nodes), 2, replace=False)
                if np.abs(xy[a] - xy[b]).sum() >= min_trip_m:
                    break
            sp = shortest_route(G, int(a), int(b), P[i])
            sf = safe_route(G, int(a), int(b), P[i], DEFAULT_ROUTE)
            bl = safe_route(G, int(a), int(b), Bal[i], DEFAULT_ROUTE)
            for c in sweep_cfgs:
                r = sf if c.block_risk == DEFAULT_ROUTE.block_risk else safe_route(G, int(a), int(b), P[i], c)
                sweep[c.block_risk].append((trip_hits_flood(G, r, t, flooded), r.travel_time_min - sp.travel_time_min,
                                            r.status == "no_safe_route"))
            rows.append({
                "step": int(t), "timestamp": str(ts[t]),
                "short_time": sp.travel_time_min, "safe_time": sf.travel_time_min, "base_time": bl.travel_time_min,
                "short_hit": trip_hits_flood(G, sp, t, flooded), "safe_hit": trip_hits_flood(G, sf, t, flooded),
                "base_hit": trip_hits_flood(G, bl, t, flooded),
                "safe_status": sf.status, "base_status": bl.status,
            })
    df = pd.DataFrame(rows)

    def summ(hit, tcol):
        extra = df[tcol] - df["short_time"]
        return {"trips_hitting_flood_pct": 100 * float(df[hit].mean()),
                "mean_travel_time_min": float(df[tcol].mean()),
                "mean_extra_time_min": float(extra.mean()),
                "median_extra_time_min": float(extra.median()),
                "mean_extra_time_pct": 100 * float((extra / df["short_time"]).mean())}
    res = {
        "test_season": season, "storm_moments": len(moments), "trips": len(df),
        "penalty_min_per_risk": DEFAULT_ROUTE.penalty_min, "block_risk": DEFAULT_ROUTE.block_risk,
        "shortest": summ("short_hit", "short_time"),
        "safe_lightgbm": summ("safe_hit", "safe_time") | {
            "no_safe_route_pct": 100 * float((df["safe_status"] == "no_safe_route").mean())},
        "safe_baseline_rule": summ("base_hit", "base_time") | {
            "no_safe_route_pct": 100 * float((df["base_status"] == "no_safe_route").mean())},
        "safe_lightgbm_when_safe_route_exists": {
            "trips": int((df.safe_status == "ok").sum()),
            "shortest_hit_pct": 100 * float(df.loc[df.safe_status == "ok", "short_hit"].mean()),
            "safe_hit_pct": 100 * float(df.loc[df.safe_status == "ok", "safe_hit"].mean())},
        "block_cutoff_sweep": [{"block_risk": b, "trips_hitting_flood_pct": 100 * float(np.mean([h for h, _, _ in v])),
                                "mean_extra_time_min": float(np.mean([e for _, e, _ in v])),
                                "no_safe_route_pct": 100 * float(np.mean([n for _, _, n in v]))}
                               for b, v in sweep.items()],
        "trips_where_shortest_hits": int(df["short_hit"].sum()),
        "of_those_safe_route_avoids_pct": 100 * float((~df.loc[df.short_hit, "safe_hit"]).mean())
        if df["short_hit"].any() else None,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "routing.json").write_text(json.dumps(res, indent=2))
    lines = ["| Strategy | Trips hitting a flooded segment | Mean travel time (min) | Mean extra time vs shortest (min) | Mean extra time (%) | No safe route found |",
             "|---|---|---|---|---|---|"]
    for key, label in (("shortest", "Shortest path (time only)"), ("safe_baseline_rule", "Avoid baseline-rule alerts"),
                       ("safe_lightgbm", "FloodSafe route (LightGBM risk)")):
        r = res[key]
        lines.append(f"| {label} | {r['trips_hitting_flood_pct']:.1f}% | {r['mean_travel_time_min']:.2f} | "
                     f"{r['mean_extra_time_min']:.2f} | {r['mean_extra_time_pct']:.1f}% | "
                     f"{r.get('no_safe_route_pct', 0):.1f}% |")
    ex = res["safe_lightgbm_when_safe_route_exists"]
    lines += ["", f"Trips where a safe route exists ({ex['trips']}): shortest path hits flood in "
              f"{ex['shortest_hit_pct']:.1f}%, FloodSafe route in {ex['safe_hit_pct']:.1f}%.", "",
              f"Block-cutoff sweep (penalty {DEFAULT_ROUTE.penalty_min:.0f} min per unit risk):", "",
              "| Block risk above | Trips hitting flood | Mean extra time (min) | No safe route |", "|---|---|---|---|"]
    for r in res["block_cutoff_sweep"]:
        lines.append(f"| {r['block_risk']:.2f} | {r['trips_hitting_flood_pct']:.1f}% | {r['mean_extra_time_min']:.2f} | {r['no_safe_route_pct']:.1f}% |")
    (report_dir / "routing.md").write_text("\n".join(lines) + "\n")
    if verbose:
        print(f"{len(df)} trips over {len(moments)} storm moments in test season {season}")
        print("\n".join(lines))
        print(f"trips where shortest path hits flood: {res['trips_where_shortest_hits']}, "
              f"FloodSafe route avoids it in {res['of_those_safe_route_avoids_pct']:.1f}% of them")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    a = ap.parse_args()
    evaluate_routing(a.data)


if __name__ == "__main__":
    main()
