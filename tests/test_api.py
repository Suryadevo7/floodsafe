import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from floodsafe.api import create_app
from floodsafe.config import HISTORY_STEPS
from floodsafe.features import City, load_season
from floodsafe.model import load_model, predict_matrix


@pytest.fixture(scope="module")
def ctx(small_model, tmp_path_factory):
    logs = tmp_path_factory.mktemp("logs")
    app = create_app(small_model["data"], small_model["models"], logs, small_model["reports"])
    rain = pd.read_parquet(small_model["data"] / "observed/rainfall.parquet")
    return {"client": TestClient(app), "rain": rain[rain.season == 2025], "logs": logs, **small_model}


def payload(rain, step, drop=()):
    g = rain[rain.step == step]
    return {"timestamp": g.timestamp.iloc[0].isoformat(),
            "readings": [{"gauge_id": a, "rain_mm": None if np.isnan(b) else float(b)}
                         for a, b in zip(g.gauge_id, g.rain_mm) if a not in drop]}


def test_health(ctx):
    r = ctx["client"].get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_stream_matches_batch_predictions_and_is_logged(ctx):
    """Online features/predictions over a rolling buffer == offline batch scoring."""
    c, rain = ctx["client"], ctx["rain"]
    start, n = 1200, HISTORY_STEPS + 10
    for step in range(start, start + n):
        assert c.post("/rainfall", json=payload(rain, step)).status_code == 200
    online = np.array([f["properties"]["risk"] for f in c.get("/risk").json()["features"]])
    city = City.load(ctx["data"])
    booster, _ = load_model(ctx["models"])
    dyn, *_ = load_season(ctx["data"], 2025, city)
    batch = predict_matrix(booster, dyn, city, np.array([start + n - 1]))[0]
    # the API only holds 26 h of history, batch holds the whole season; features only look back 24 h
    np.testing.assert_allclose(online, batch, atol=2e-3)
    con = ctx["client"].app.state.fs.db
    assert con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == n * len(city.segments)


def test_risk_geojson(ctx):
    d = ctx["client"].get("/risk").json()
    assert d["type"] == "FeatureCollection"
    f = d["features"][0]
    assert f["geometry"]["type"] == "LineString" and len(f["geometry"]["coordinates"]) == 2
    assert 0 <= f["properties"]["risk"] <= 1
    assert {"segment_id", "level", "is_underpass"} <= set(f["properties"])


def test_route_endpoint(ctx):
    c = ctx["client"]
    d = c.get("/route", params={"from": 0, "to": 150}).json()
    assert {"safe", "shortest", "comparison"} <= set(d)
    if d["safe"]["status"] == "ok":
        assert d["safe"]["high_risk_segments"] == 0
    assert d["safe"]["travel_time_min"] >= d["shortest"]["travel_time_min"] - 1e-6
    # lat,lon input
    g = c.get("/risk").json()["features"][0]["geometry"]["coordinates"][0]
    assert c.get("/route", params={"from": f"{g[1]},{g[0]}", "to": 150}).status_code == 200
    assert c.get("/route", params={"from": "nowhere", "to": 1}).status_code == 422
    assert c.get("/route", params={"from": 999999, "to": 1}).status_code == 404


@pytest.mark.parametrize("bad", [
    {"timestamp": "2025-07-01T10:07:00", "readings": [{"gauge_id": "G00", "rain_mm": 1.0}]},   # off-grid
    {"timestamp": "2025-07-01T10:15:00", "readings": [{"gauge_id": "G00", "rain_mm": -1.0}]},  # negative
    {"timestamp": "2025-07-01T10:15:00", "readings": [{"gauge_id": "G00", "rain_mm": 900}]},   # absurd
    {"timestamp": "2025-07-01T10:15:00", "readings": []},                                      # empty
    {"timestamp": "2025-07-01T10:15:00", "readings": [{"gauge_id": "G00", "rain_mm": 1},
                                                      {"gauge_id": "G00", "rain_mm": 2}]},     # duplicate
    {"timestamp": "2025-07-01T10:15:00", "readings": [{"gauge_id": "G99", "rain_mm": 1.0}]},   # unknown gauge
    {"readings": [{"gauge_id": "G00", "rain_mm": 1.0}]},                                       # no timestamp
])
def test_rainfall_validation(ctx, bad):
    assert ctx["client"].post("/rainfall", json=bad).status_code == 422


def test_missing_gauges_are_handled(ctx):
    c, rain = ctx["client"], ctx["rain"]
    last = pd.Timestamp(c.get("/health").json()["latest_timestamp"])
    step0 = int(rain.loc[rain.timestamp == last, "step"].iloc[0]) + 1
    dead = ["G00", "G01"]
    for k in range(6):
        r = c.post("/rainfall", json=payload(rain, step0 + k, drop=dead))
        assert r.status_code == 200
        body = r.json()
        assert set(dead) <= set(body["missing_gauges"])
    stale = {a["gauge_id"] for a in body["gauge_alerts"] if a["type"] == "stale"}
    assert set(dead) <= stale
    h = c.get("/health").json()
    assert h["status"] == "ok_with_alerts" and h["gauges_reporting"] <= h["gauges_total"] - 2
    risks = [f["properties"]["risk"] for f in c.get("/risk").json()["features"]]
    assert np.all(np.isfinite(risks))


def test_gap_in_stream_and_single_gauge(ctx):
    c, rain = ctx["client"], ctx["rain"]
    last = pd.Timestamp(c.get("/health").json()["latest_timestamp"])
    ts = last + pd.Timedelta(hours=3)               # 3 h with no data at all
    r = c.post("/rainfall", json={"timestamp": ts.isoformat(), "readings": [{"gauge_id": "G02", "rain_mm": 4.0}]})
    assert r.status_code == 200
    assert len(r.json()["missing_gauges"]) == len(City.load(ctx["data"]).gauges) - 1
    assert c.get("/health").json()["latest_timestamp"] == str(ts)


def test_monitoring_and_metrics(ctx):
    m = ctx["client"].get("/monitoring").json()
    assert "gauges" in m
    assert ctx["client"].get("/metrics").status_code == 200
    assert len(ctx["client"].get("/underpasses").json()) >= 0


def test_degraded_without_model(tmp_path, small_data):
    app = create_app(small_data, tmp_path / "no_model", tmp_path / "logs", tmp_path)
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "degraded"
    assert c.get("/risk").status_code == 503
