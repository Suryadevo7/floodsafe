import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from floodsafe.config import SimConfig  # noqa: E402

# Small but non-trivial world so the full pipeline runs in seconds in CI.
SMALL = SimConfig(seed=7, grid_w=14, grid_h=12, n_zones=4, n_gauges=6,
                  seasons=(2023, 2024, 2025), season_days=40)


@pytest.fixture(scope="session")
def small_cfg():
    return SMALL


@pytest.fixture(scope="session")
def small_data(tmp_path_factory, small_cfg):
    from floodsafe.generate import generate
    out = tmp_path_factory.mktemp("data")
    generate(small_cfg, out, verbose=False)
    return out


@pytest.fixture(scope="session")
def small_model(tmp_path_factory, small_data):
    """Train + evaluate on the small world once per test session."""
    from floodsafe.evaluate import evaluate
    from floodsafe.train import train
    models = tmp_path_factory.mktemp("models")
    reports = tmp_path_factory.mktemp("reports")
    meta = train(small_data, models, neg_frac=0.3, rounds=300, verbose=False)
    results = evaluate(small_data, models, reports, verbose=False)
    return {"models": models, "reports": reports, "meta": meta, "results": results, "data": small_data}
