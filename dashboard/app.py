"""FloodSafe dashboard: live risk map, route planner, underpasses, model metrics.

Talks only to the FastAPI service (FLOODSAFE_API, default http://localhost:8000).
"""
from __future__ import annotations

import os

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

API = os.environ.get("FLOODSAFE_API", "http://localhost:8000")
st.set_page_config(page_title="FloodSafe", page_icon="🌧️", layout="wide")


def get(path: str, **params):
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=20)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"API error on {path}: {e}")
        return None


def risk_rgb(r: float, level: str) -> list[int]:
    if level == "blocked":
        return [200, 30, 45, 230]
    if level == "warning":
        return [245, 150, 30, 220]
    return [60, 150, 110, 150]


def segment_frame(geo: dict) -> pd.DataFrame:
    rows = []
    for f in geo["features"]:
        p = f["properties"]
        rows.append({"path": f["geometry"]["coordinates"], "risk": p["risk"], "level": p["level"],
                     "segment_id": p["segment_id"], "road_type": p["road_type"],
                     "underpass": "yes" if p["is_underpass"] else "no",
                     "color": risk_rgb(p["risk"], p["level"]),
                     "width": 40 if p["is_underpass"] else (25 if p["road_type"] == "arterial" else 14)})
    return pd.DataFrame(rows)


def view_for(df: pd.DataFrame) -> pdk.ViewState:
    pts = [c for path in df["path"] for c in path]
    lon = sum(p[0] for p in pts) / len(pts)
    lat = sum(p[1] for p in pts) / len(pts)
    return pdk.ViewState(latitude=lat, longitude=lon, zoom=12.25, pitch=0)


def deck(layers, view) -> pdk.Deck:
    return pdk.Deck(layers=layers, initial_view_state=view, map_style="light",
                    tooltip={"text": "segment {segment_id}\nrisk {risk}\n{level} · {road_type} · underpass {underpass}"})


st.title("FloodSafe — road waterlogging risk, next 2 hours")
st.caption(f"Synthetic city · API: {API}")

tab_map, tab_route, tab_under, tab_model = st.tabs(["Live risk map", "Route planner", "High-risk underpasses",
                                                    "Model & monitoring"])

with tab_map:
    @st.fragment(run_every="5s")
    def live_map():
        health = get("/health")
        geo = get("/risk")
        if not health or not geo or not geo["features"]:
            st.info("Waiting for data — start the simulator: `make simulate`")
            return
        s = geo["properties"]
        c = st.columns(5)
        c[0].metric("Data time", (s.get("timestamp") or "—")[5:16])
        c[1].metric("Segments on warning", s.get("alerts", 0))
        c[2].metric("Blocked for routing", s.get("blocked_for_routing", 0))
        c[3].metric("Underpasses on warning", s.get("underpasses_on_alert", 0))
        c[4].metric("Gauges reporting", f"{health.get('gauges_reporting', 0)}/{health.get('gauges_total', 0)}")
        if health.get("warming_up"):
            st.warning("Warming up: less than 24 h of rainfall history received; risk may be underestimated.")
        for a in health.get("gauge_alerts", []):
            st.warning(f"Gauge alert ({a['type']}): {a['message']}")
        df = segment_frame(geo)
        layer = pdk.Layer("PathLayer", df, get_path="path", get_color="color", get_width="width",
                          width_min_pixels=2, pickable=True)
        st.pydeck_chart(deck([layer], view_for(df)), height=560)
        st.caption("Green: low risk · Orange: warning (risk ≥ alert threshold) · Red: blocked for routing "
                   "(risk > 0.5). Thicker lines are underpasses and arterials.")
    live_map()

with tab_route:
    st.subheader("Safe route vs shortest route")
    c1, c2, c3 = st.columns([1, 1, 2])
    src = c1.text_input("From (node id or lat,lon)", "0")
    dst = c2.text_input("To (node id or lat,lon)", "1079")
    if c3.button("Plan route", type="primary") or "route" in st.session_state:
        d = get("/route", **{"from": src, "to": dst})
        if d:
            st.session_state["route"] = True
            sf, sp, cmp_ = d["safe"], d["shortest"], d["comparison"]
            t = pd.DataFrame([
                {"route": "FloodSafe (safe)", "status": sf["status"], "travel time (min)": sf["travel_time_min"],
                 "max risk": sf["max_risk"], "mean risk": sf["mean_risk"], "blocked segments": sf["high_risk_segments"]},
                {"route": "Shortest", "status": sp["status"], "travel time (min)": sp["travel_time_min"],
                 "max risk": sp["max_risk"], "mean risk": sp["mean_risk"], "blocked segments": sp["high_risk_segments"]},
            ])
            st.dataframe(t, hide_index=True, width="stretch")
            if not cmp_["safe_route_found"]:
                st.error("No route avoids every blocked segment — showing the least-risk route. Consider delaying the trip.")
            else:
                st.success(f"Safe route adds {cmp_['extra_time_min']:.1f} min and avoids "
                           f"{cmp_['shortest_blocked_segments']} blocked segment(s) on the shortest route.")
            geo = get("/risk")
            bg = segment_frame(geo) if geo and geo["features"] else pd.DataFrame()
            layers = []
            if len(bg):
                bg["color"] = bg["color"].apply(lambda c: c[:3] + [90])
                layers.append(pdk.Layer("PathLayer", bg, get_path="path", get_color="color", get_width=12,
                                        width_min_pixels=1))
            rt = pd.DataFrame([{"path": sp["geometry"]["coordinates"], "color": [120, 40, 200], "name": "shortest"},
                               {"path": sf["geometry"]["coordinates"], "color": [20, 110, 230], "name": "safe"}])
            layers.append(pdk.Layer("PathLayer", rt, get_path="path", get_color="color", get_width=45,
                                    width_min_pixels=5, pickable=True))
            view = view_for(bg) if len(bg) else view_for(rt)
            st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style="light",
                                     tooltip={"text": "{name}"}), height=520)
            st.caption("Blue: FloodSafe route · Purple: shortest route · background coloured by current risk.")

with tab_under:
    st.subheader("Underpasses ranked by current risk")
    u = get("/underpasses", limit=100)
    if u:
        df = pd.DataFrame(u)
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"risk": st.column_config.ProgressColumn("risk", min_value=0, max_value=1)})

with tab_model:
    m = get("/metrics") or {}
    if "metrics" in m:
        for season in m["metrics"]["test_seasons"]:
            r = m["metrics"][str(season)]
            st.subheader(f"Held-out test season {season}")
            rows = []
            for k, label in (("lightgbm", "LightGBM"), ("baseline", "Baseline rule")):
                x = r[k]
                rows.append({"model": label, "precision": x["precision"], "recall": x["recall"],
                             "PR-AUC": x["pr_auc"], "event recall": x["event_recall"],
                             "mean lead time (min)": x["mean_lead_min"]})
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
            st.caption(f"Baseline: {m['metrics']['baseline_rule']}. LightGBM threshold "
                       f"{m['metrics']['threshold']:.4f} chosen for 90% recall on the validation season.")
            st.dataframe(pd.DataFrame(r["lightgbm_tradeoff"]).round(4), hide_index=True, width="stretch")
    if "routing" in m:
        rr = m["routing"]
        st.subheader(f"Routing on {rr['trips']} storm trips")
        st.dataframe(pd.DataFrame([
            {"strategy": k, "trips hitting flood %": rr[k]["trips_hitting_flood_pct"],
             "mean extra time (min)": rr[k]["mean_extra_time_min"]}
            for k in ("shortest", "safe_baseline_rule", "safe_lightgbm")]).round(2), hide_index=True, width="stretch")
    if "model" in m:
        st.subheader("Feature importance (gain)")
        fi = pd.Series(m["model"]["feature_importance_gain"]).sort_values()
        st.bar_chart(fi, horizontal=True)
    mon = get("/monitoring")
    if mon and "drift_psi" in mon:
        st.subheader("Live rainfall drift (PSI vs training season)")
        st.dataframe(pd.DataFrame(mon["drift_psi"]).T, width="stretch")
        st.caption(mon.get("drift_note", ""))
    if "monitoring" in m:
        st.subheader("Offline drift by season (PSI vs training season)")
        st.dataframe(pd.DataFrame({s: {k: v["psi"] for k, v in d.items()}
                                   for s, d in m["monitoring"]["drift"].items()}).round(3), width="stretch")
