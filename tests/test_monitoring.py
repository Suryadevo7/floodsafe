import numpy as np

from floodsafe.monitoring import gauge_status, psi, psi_status


def test_psi_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    x = np.where(rng.random(50_000) < 0.7, 0, rng.gamma(1, 3, 50_000))
    y = np.where(rng.random(50_000) < 0.7, 0, rng.gamma(1, 3, 50_000))
    assert psi(x, y) < 0.01 and psi_status(psi(x, y)) == "stable"


def test_psi_flags_wetter_climate():
    rng = np.random.default_rng(1)
    x = np.where(rng.random(50_000) < 0.7, 0, rng.gamma(1, 3, 50_000))
    y = np.where(rng.random(50_000) < 0.4, 0, rng.gamma(1, 8, 50_000))
    assert psi_status(psi(x, y)) == "major"


def test_stale_and_stuck_gauge_alerts():
    T = 20
    G = np.random.default_rng(2).gamma(1, 2, (T, 3))
    G[-5:, 0] = np.nan            # dead for 75 min
    G[-9:, 1] = 3.3               # stuck at 3.3 mm for > 2 h
    st = gauge_status(G, ["A", "B", "C"])
    kinds = {a["gauge_id"]: a["type"] for a in st["alerts"]}
    assert kinds == {"A": "stale", "B": "stuck"}
    assert st["reporting"] == 2
