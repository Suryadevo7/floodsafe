"""Replay a test-season storm to the API as a live stream of gauge readings.

The 24 h before the storm is sent first (fast) so the API has full history,
then the storm is streamed one 15-minute step at a time. Readings that the
gauges did not deliver (NaN) are simply left out of the payload, exactly as a
dead sensor would behave. Ground truth is used only to print what actually
happened, for comparison.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import DATA_DIR, DEFAULT_SPLIT, HISTORY_STEPS


def pick_storm(data_dir: Path, season: int) -> int:
    """Step at which the most segments flood during the following 2 h."""
    f = pd.read_parquet(data_dir / "ground_truth/flood.parquet")
    f = f[f["season"] == season]
    per_step = f.groupby("step")["segment_id"].nunique()
    peak = int(per_step.idxmax())
    return max(HISTORY_STEPS, peak - 12)    # start streaming 3 h before peak flooding


def replay(api: str, data_dir: Path = DATA_DIR, season: int | None = None, start: int | None = None,
           steps: int = 24, delay: float = 0.5, drop_gauges: list[str] | None = None, verbose=True) -> list[dict]:
    data_dir = Path(data_dir)
    season = season or DEFAULT_SPLIT.test[0]
    start = pick_storm(data_dir, season) if start is None else start
    rain = pd.read_parquet(data_dir / "observed/rainfall.parquet")
    rain = rain[(rain.season == season) & (rain.step >= start - HISTORY_STEPS) & (rain.step < start + steps)]
    flood = pd.read_parquet(data_dir / "ground_truth/flood.parquet")
    flood = flood[flood.season == season]
    flooded_at = flood.groupby("step")["segment_id"].nunique()
    drop = set(drop_gauges or [])
    s = requests.Session()
    out = []
    if verbose:
        print(f"replaying season {season} steps {start - HISTORY_STEPS}..{start + steps - 1} to {api} "
              f"(warm-up {HISTORY_STEPS} steps, then {steps} live steps)")
    for step, grp in rain.groupby("step", sort=True):
        readings = [{"gauge_id": g, "rain_mm": float(v)} for g, v in zip(grp.gauge_id, grp.rain_mm)
                    if not np.isnan(v) and g not in drop]
        if not readings:
            continue
        payload = {"timestamp": grp.timestamp.iloc[0].isoformat(), "readings": readings}
        r = s.post(f"{api}/rainfall", json=payload, timeout=30)
        r.raise_for_status()
        if step < start:
            continue
        body = r.json()
        rs = body["risk_summary"]
        actual = int(flooded_at.get(step, 0))
        rec = {"step": int(step), "timestamp": body["timestamp"], "gauges_sent": len(readings),
               "max_rain_mm": float(np.nanmax(grp.rain_mm)) if grp.rain_mm.notna().any() else 0.0,
               "alerts": rs["alerts"], "blocked": rs["blocked_for_routing"], "max_risk": rs["max_risk"],
               "underpass_alerts": rs["underpasses_on_alert"], "actually_flooded_now": actual,
               "gauge_alerts": [a["gauge_id"] + ":" + a["type"] for a in body["gauge_alerts"]]}
        out.append(rec)
        if verbose:
            print(f"{rec['timestamp']}  gauges={rec['gauges_sent']:>2}  max15m={rec['max_rain_mm']:5.1f}mm  "
                  f"alerts={rec['alerts']:>4}  blocked={rec['blocked']:>4}  underpass_alerts={rec['underpass_alerts']:>2}  "
                  f"flooded_now(truth)={actual:>4}  {' '.join(rec['gauge_alerts'])}")
        time.sleep(delay)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--start", type=int, default=None, help="season step to start streaming at")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between live steps")
    ap.add_argument("--drop-gauge", action="append", default=[], help="simulate a dead gauge (repeatable)")
    a = ap.parse_args()
    replay(a.api, a.data, a.season, a.start, a.steps, a.delay, a.drop_gauge)


if __name__ == "__main__":
    main()
