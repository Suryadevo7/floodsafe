import numpy as np
import pandas as pd
import pytest

from floodsafe.config import RouteConfig
from floodsafe.routing import build_graph, safe_route, shortest_route


@pytest.fixture(scope="module")
def graph(small_data):
    segs = pd.read_parquet(small_data / "city/segments.parquet")
    return build_graph(segs), segs


@pytest.mark.parametrize("seed", range(5))
def test_safe_route_never_uses_blocked_segments(graph, seed):
    G, segs = graph
    rng = np.random.default_rng(seed)
    risk = rng.beta(0.5, 2.0, len(segs))       # many segments above the cutoff
    cfg = RouteConfig(block_risk=0.5)
    nodes = list(G.nodes)
    checked = 0
    for _ in range(40):
        a, b = rng.choice(nodes, 2, replace=False)
        r = safe_route(G, int(a), int(b), risk, cfg)
        if r.status == "ok":
            checked += 1
            assert all(risk[s] <= cfg.block_risk for s in r.segments)
            assert r.high_risk_segments == 0
        else:
            assert r.status in {"no_safe_route", "no_path"}
    assert checked > 0


def test_zero_risk_safe_equals_shortest(graph):
    G, segs = graph
    risk = np.zeros(len(segs))
    a, b = list(G.nodes)[0], list(G.nodes)[-1]
    assert safe_route(G, a, b, risk).travel_time_min == pytest.approx(shortest_route(G, a, b).travel_time_min)


def test_route_detours_around_blocked_segment(graph):
    G, segs = graph
    a, b = list(G.nodes)[0], list(G.nodes)[-1]
    sp = shortest_route(G, a, b)
    risk = np.zeros(len(segs))
    risk[sp.segments[len(sp.segments) // 2]] = 0.99
    sf = safe_route(G, a, b, risk)
    assert sf.status == "ok"
    assert sp.segments[len(sp.segments) // 2] not in sf.segments
    assert sf.travel_time_min >= sp.travel_time_min


def test_no_safe_route_is_reported(graph):
    G, segs = graph
    a, b = list(G.nodes)[0], list(G.nodes)[-1]
    risk = np.ones(len(segs))                 # everything blocked
    r = safe_route(G, a, b, risk)
    assert r.status == "no_safe_route"
    assert r.high_risk_segments > 0
