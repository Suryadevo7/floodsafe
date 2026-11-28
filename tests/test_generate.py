import hashlib

import pandas as pd

from floodsafe.generate import generate


def _digest(path):
    return hashlib.sha256(pd.read_parquet(path).to_csv(index=False).encode()).hexdigest()


FILES = ["city/segments.parquet", "city/gauges.parquet", "observed/rainfall.parquet",
         "ground_truth/flood.parquet"]


def test_generator_is_deterministic(tmp_path, small_cfg):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(small_cfg, a, verbose=False)
    generate(small_cfg, b, verbose=False)
    for f in FILES:
        assert _digest(a / f) == _digest(b / f), f


def test_different_seed_changes_world(tmp_path, small_cfg):
    from dataclasses import replace
    generate(small_cfg, tmp_path / "a", verbose=False)
    generate(replace(small_cfg, seed=small_cfg.seed + 1), tmp_path / "b", verbose=False)
    assert _digest(tmp_path / "a/observed/rainfall.parquet") != _digest(tmp_path / "b/observed/rainfall.parquet")


def test_city_structure(small_data, small_cfg):
    segs = pd.read_parquet(small_data / "city/segments.parquet")
    for col in ["length_m", "elevation", "slope", "drain_capacity_mmhr", "road_type",
                "is_underpass", "near_water", "zone"]:
        assert col in segs
    assert segs["zone"].nunique() == small_cfg.n_zones
    assert (segs["drain_capacity_mmhr"] > 0).all()


def test_sensor_faults_present_and_truth_separate(small_data):
    obs = pd.read_parquet(small_data / "observed/rainfall.parquet")
    true = pd.read_parquet(small_data / "ground_truth/rain_true.parquet")
    assert obs["rain_mm"].isna().mean() > 0          # missing readings injected
    assert true["rain_mm"].notna().all()               # truth is complete
    assert "flood" not in " ".join(obs.columns)        # no label in observed data
    faults = pd.read_parquet(small_data / "ground_truth/sensor_faults.parquet")
    assert {"missing", "stuck"} <= set(faults["fault"])


def test_timestamps_from_season_not_clock(small_data):
    obs = pd.read_parquet(small_data / "observed/rainfall.parquet")
    first = obs.groupby("season")["timestamp"].min()
    for season, ts in first.items():
        assert ts == pd.Timestamp(f"{season}-06-01")
