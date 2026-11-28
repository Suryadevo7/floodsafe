"""FastAPI service: ingest live gauge readings, serve segment risk and safe routes.

Endpoints
    POST /rainfall   new gauge readings for one 15-minute step
    GET  /risk       current risk for every segment (GeoJSON)
    GET  /route      safe route + shortest route with risk summary
    GET  /health     liveness, model + data status, gauge alerts
    GET  /monitoring PSI drift of the live buffer vs training + gauge alerts
    GET  /underpasses  underpasses ranked by current risk
    GET  /metrics    offline evaluation results
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import duckdb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator, model_validator

from .config import DATA_DIR, DEFAULT_ROUTE, HISTORY_STEPS, LOG_DIR, MODEL_DIR, REPORT_DIR, STEP_MIN
from .features import FEATURES, City, latest_features
from .monitoring import drift_against_reference, gauge_status
from .routing import build_graph, nearest_node, safe_route, shortest_route

BUFFER_STEPS = HISTORY_STEPS + 8
MAX_RAIN_MM_PER_STEP = 250.0
log = logging.getLogger("floodsafe.api")


# ----------------------------------------------------------------------- schemas
class GaugeReading(BaseModel):
    gauge_id: str = Field(min_length=1, max_length=16)
    rain_mm: float | None = Field(default=None, ge=0.0, le=MAX_RAIN_MM_PER_STEP,
                                  description="Rain in the 15-min step (mm). null = gauge reported a fault.")


class RainfallBatch(BaseModel):
    timestamp: datetime = Field(description="Start of the 15-minute step the readings cover")
    readings: list[GaugeReading] = Field(min_length=1, max_length=500)

    @field_validator("timestamp")
    @classmethod
    def _on_grid(cls, v: datetime) -> datetime:
        if v.tzinfo is not None:
            v = v.astimezone(timezone.utc).replace(tzinfo=None)
        if v.minute % STEP_MIN or v.second or v.microsecond:
            raise ValueError(f"timestamp must be aligned to a {STEP_MIN}-minute boundary")
        return v

    @model_validator(mode="after")
    def _unique(self):
        ids = [r.gauge_id for r in self.readings]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate gauge_id in readings")
        return self


# ------------------------------------------------------------------------- state
class State:
    def __init__(self, data_dir: Path, model_dir: Path, log_dir: Path, report_dir: Path):
        self.data_dir, self.model_dir, self.log_dir, self.report_dir = map(Path, (data_dir, model_dir, log_dir, report_dir))
        self.lock = threading.Lock()
        self.ready = False
        self.error: str | None = None
        self.times: list[pd.Timestamp] = []
        self.buffer = np.empty((0, 0))
        self.risk: np.ndarray | None = None
        self.risk_time: pd.Timestamp | None = None
        self.n_predictions = 0
        try:
            self._load()
        except Exception as e:  # service still starts; /health reports why it is degraded
            self.error = f"{type(e).__name__}: {e}"
            log.error("startup failed: %s", self.error)

    def _load(self):
        import lightgbm as lgb
        self.city = City.load(self.data_dir)
        self.nodes = pd.read_parquet(self.data_dir / "city/nodes.parquet")
        self.graph = build_graph(self.city.segments)
        self.booster = lgb.Booster(model_file=str(self.model_dir / "lgbm.txt"))
        self.meta = json.loads((self.model_dir / "model_meta.json").read_text())
        ref = self.model_dir / "drift_reference.json"
        self.drift_ref = json.loads(ref.read_text()) if ref.exists() else None
        self.gauge_ids = self.city.gauge_ids
        self.gauge_index = {g: i for i, g in enumerate(self.gauge_ids)}
        self.buffer = np.empty((0, len(self.gauge_ids)))
        self.threshold = float(self.meta["threshold"])
        self.model_version = f"lgbm-it{self.meta['best_iteration']}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.db = duckdb.connect(str(self.log_dir / "predictions.duckdb"))
        self.db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            step_ts TIMESTAMP, segment_id INTEGER, risk FLOAT, alert BOOLEAN,
            gauges_reporting INTEGER, model_version VARCHAR, logged_at TIMESTAMP)""")
        # geometry cache for GeoJSON
        n = self.nodes.set_index("node_id")
        s = self.city.segments
        self.coords = np.stack([n.loc[s["u"], ["lon", "lat"]].to_numpy(), n.loc[s["v"], ["lon", "lat"]].to_numpy()], axis=1)
        self.ready = True
        log.info("loaded model %s, %d segments, %d gauges", self.model_version, len(s), len(self.gauge_ids))

    # -- ingest ----------------------------------------------------------------
    def ingest(self, batch: RainfallBatch) -> dict:
        ts = pd.Timestamp(batch.timestamp)
        unknown = [r.gauge_id for r in batch.readings if r.gauge_id not in self.gauge_index]
        if unknown:
            raise HTTPException(422, f"unknown gauge_id(s): {unknown}")
        row = np.full(len(self.gauge_ids), np.nan)
        for r in batch.readings:
            row[self.gauge_index[r.gauge_id]] = np.nan if r.rain_mm is None else r.rain_mm
        step = pd.Timedelta(minutes=STEP_MIN)
        with self.lock:
            if self.times and ts <= self.times[-1]:
                if ts < self.times[0]:
                    raise HTTPException(409, f"timestamp {ts} is older than the {BUFFER_STEPS}-step buffer")
                i = int((ts - self.times[0]) / step)
                old = self.buffer[i]
                self.buffer[i] = np.where(np.isnan(row), old, row)      # late readings fill gaps
            else:
                if self.times:
                    gap = int((ts - self.times[-1]) / step) - 1
                    if gap > 0:   # steps with no data at all -> every gauge missing
                        gap = min(gap, BUFFER_STEPS)
                        self.times += [self.times[-1] + step * (k + 1) for k in range(gap)]
                        self.buffer = np.vstack([self.buffer, np.full((gap, len(self.gauge_ids)), np.nan)])
                self.times.append(ts)
                self.buffer = np.vstack([self.buffer, row[None, :]])
                if len(self.times) > BUFFER_STEPS:
                    self.times = self.times[-BUFFER_STEPS:]
                    self.buffer = self.buffer[-BUFFER_STEPS:]
            self._predict()
            missing = [g for g, v in zip(self.gauge_ids, self.buffer[-1]) if np.isnan(v)]
            status = gauge_status(self.buffer, self.gauge_ids)
            return {"timestamp": str(self.times[-1]), "accepted": len(batch.readings),
                    "missing_gauges": missing, "gauge_alerts": status["alerts"],
                    "warming_up": len(self.times) < HISTORY_STEPS, "risk_summary": self.summary()}

    def _predict(self):
        X = latest_features(self.buffer, self.city)[FEATURES]
        self.risk = self.booster.predict(X).astype(np.float64)
        self.risk_time = self.times[-1]
        alert = self.risk >= self.threshold
        reporting = int((~np.isnan(self.buffer[-1])).sum())
        df = pd.DataFrame({"step_ts": self.risk_time, "segment_id": np.arange(len(self.risk), dtype=np.int32),
                           "risk": self.risk.astype(np.float32), "alert": alert, "gauges_reporting": reporting,
                           "model_version": self.model_version,
                           "logged_at": pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))})
        self.db.execute("INSERT INTO predictions SELECT * FROM df")
        self.n_predictions += len(df)
        log.info("prediction step=%s segments=%d alerts=%d max_risk=%.3f gauges_reporting=%d/%d",
                 self.risk_time, len(df), int(alert.sum()), float(self.risk.max()), reporting, len(self.gauge_ids))

    def summary(self) -> dict:
        if self.risk is None:
            return {"timestamp": None}
        r = self.risk
        up = self.city.static["is_underpass"].to_numpy().astype(bool)
        return {"timestamp": str(self.risk_time), "segments": int(len(r)), "threshold": self.threshold,
                "alerts": int((r >= self.threshold).sum()),
                "blocked_for_routing": int((r > DEFAULT_ROUTE.block_risk).sum()),
                "max_risk": round(float(r.max()), 4), "mean_risk": round(float(r.mean()), 4),
                "underpasses_on_alert": int((r[up] >= self.threshold).sum())}

    def current_risk(self) -> np.ndarray:
        if self.risk is None:
            return np.zeros(len(self.city.segments))
        return self.risk


def risk_level(r: float, thr: float) -> str:
    if r > DEFAULT_ROUTE.block_risk:
        return "blocked"
    if r >= thr:
        return "warning"
    return "low"


# ---------------------------------------------------------------------------- app
def create_app(data_dir: Path | None = None, model_dir: Path | None = None, log_dir: Path | None = None,
               report_dir: Path | None = None) -> FastAPI:
    logging.basicConfig(level=os.environ.get("FLOODSAFE_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    state = State(data_dir or DATA_DIR, model_dir or MODEL_DIR, log_dir or LOG_DIR, report_dir or REPORT_DIR)
    app = FastAPI(title="FloodSafe API", version="0.1.0",
                  description="Road waterlogging risk (next 2 h) and flood-aware routing for a synthetic city.")
    app.state.fs = state

    def need_ready():
        if not state.ready:
            raise HTTPException(503, f"service not ready: {state.error}")

    @app.get("/health")
    def health():
        out = {"status": "ok" if state.ready else "degraded", "error": state.error}
        if state.ready:
            st = gauge_status(state.buffer, state.gauge_ids) if len(state.times) else \
                {"reporting": 0, "total": len(state.gauge_ids), "alerts": []}
            out.update(model_version=state.model_version, threshold=state.threshold,
                       latest_timestamp=str(state.times[-1]) if state.times else None,
                       buffer_steps=len(state.times), warming_up=len(state.times) < HISTORY_STEPS,
                       gauges_reporting=st["reporting"], gauges_total=st["total"], gauge_alerts=st["alerts"],
                       predictions_logged=state.n_predictions)
            if st["alerts"]:
                out["status"] = "ok_with_alerts"
        return out

    @app.post("/rainfall")
    def post_rainfall(batch: RainfallBatch):
        need_ready()
        return state.ingest(batch)

    @app.get("/risk")
    def get_risk(min_risk: Annotated[float, Query(ge=0, le=1)] = 0.0):
        need_ready()
        r = state.current_risk()
        s = state.city.segments
        feats = []
        for i in np.flatnonzero(r >= min_risk):
            feats.append({"type": "Feature",
                          "geometry": {"type": "LineString", "coordinates": state.coords[i].round(6).tolist()},
                          "properties": {"segment_id": int(i), "risk": round(float(r[i]), 4),
                                         "level": risk_level(float(r[i]), state.threshold),
                                         "road_type": s.at[i, "road_type"], "zone": int(s.at[i, "zone"]),
                                         "is_underpass": bool(s.at[i, "is_underpass"])}})
        return {"type": "FeatureCollection", "features": feats, "properties": state.summary()}

    def parse_point(p: str) -> int:
        try:
            if "," in p:
                lat, lon = (float(v) for v in p.split(","))
                return nearest_node(state.nodes, lat, lon)
            n = int(p)
        except ValueError:
            raise HTTPException(422, f"'{p}' is neither a node id nor 'lat,lon'")
        if n not in state.graph:
            raise HTTPException(404, f"node {n} not in road network")
        return n

    def route_json(route) -> dict:
        d = route.to_dict()
        d["travel_time_min"] = round(d["travel_time_min"], 2)
        d["max_risk"], d["mean_risk"] = round(d["max_risk"], 4), round(d["mean_risk"], 4)
        n = state.nodes.set_index("node_id")
        d["geometry"] = {"type": "LineString",
                         "coordinates": n.loc[route.nodes, ["lon", "lat"]].round(6).to_numpy().tolist()}
        return d

    @app.get("/route")
    def get_route(from_: Annotated[str, Query(alias="from", description="node id or 'lat,lon'")],
                  to: Annotated[str, Query(description="node id or 'lat,lon'")]):
        need_ready()
        a, b = parse_point(from_), parse_point(to)
        r = state.current_risk()
        sp = shortest_route(state.graph, a, b, r)
        sf = safe_route(state.graph, a, b, r, DEFAULT_ROUTE)
        if sp.status == "no_path":
            raise HTTPException(404, "no path between these points")
        return {"from_node": a, "to_node": b, "risk_timestamp": str(state.risk_time) if state.risk_time else None,
                "safe": route_json(sf), "shortest": route_json(sp),
                "comparison": {"extra_time_min": round(sf.travel_time_min - sp.travel_time_min, 2),
                               "risk_avoided": round(sp.max_risk - sf.max_risk, 4),
                               "shortest_blocked_segments": sp.high_risk_segments,
                               "safe_route_found": sf.status == "ok"},
                "settings": {"penalty_min_per_risk": DEFAULT_ROUTE.penalty_min, "block_risk": DEFAULT_ROUTE.block_risk}}

    @app.get("/underpasses")
    def underpasses(limit: Annotated[int, Query(ge=1, le=500)] = 20):
        need_ready()
        r = state.current_risk()
        s = state.city.segments
        up = s.index[s["is_underpass"]]
        rows = [{"segment_id": int(i), "risk": round(float(r[i]), 4), "level": risk_level(float(r[i]), state.threshold),
                 "zone": int(s.at[i, "zone"]), "road_type": s.at[i, "road_type"],
                 "lat": float(s.at[i, "lat"]), "lon": float(s.at[i, "lon"])} for i in up]
        return sorted(rows, key=lambda d: -d["risk"])[:limit]

    @app.get("/monitoring")
    def monitoring():
        need_ready()
        out = {"gauges": gauge_status(state.buffer, state.gauge_ids) if state.times else None}
        if state.drift_ref is not None and len(state.times) >= 8:
            out["drift_psi"] = drift_against_reference(state.drift_ref, state.buffer)
            out["drift_note"] = "PSI of the live 26 h buffer vs training season; short windows are noisy."
        return out

    @app.get("/metrics")
    def metrics():
        out = {}
        for name in ("metrics", "routing", "monitoring"):
            p = state.report_dir / f"{name}.json"
            if p.exists():
                out[name] = json.loads(p.read_text())
        if state.ready:
            out["model"] = {k: state.meta[k] for k in ("threshold", "target_recall", "best_iteration",
                                                       "baseline_rain_1h_mm", "feature_importance_gain")}
        return out

    return app


app = create_app()
