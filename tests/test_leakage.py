import numpy as np
import pandas as pd
import pytest

from floodsafe.config import SplitConfig
from floodsafe.features import (DYNAMIC_FEATURES, FEATURES, City, dynamic_features,
                                gauge_matrix, make_labels)
from floodsafe.split import check_split, check_time_order, season_split


def test_split_is_by_season_and_ordered(small_cfg):
    split = season_split(list(small_cfg.seasons), SplitConfig(train=(2023,), valid=(2024,), test=(2025,)))
    assert split == {"train": [2023], "valid": [2024], "test": [2025]}
    with pytest.raises(ValueError):
        check_split({"train": [2023, 2024], "valid": [2024], "test": [2025]})
    with pytest.raises(ValueError):
        check_split({"train": [2025], "valid": [2024], "test": [2023]})


def test_timestamps_do_not_overlap(small_data):
    rain = pd.read_parquet(small_data / "observed/rainfall.parquet")
    ts = {s: rain.loc[rain.season == s, "timestamp"] for s in (2023, 2024, 2025)}
    check_time_order(ts[2023], ts[2024], ts[2025])


def test_features_are_causal(small_data):
    """Changing rainfall after step t must not change any feature at steps <= t."""
    city = City.load(small_data)
    rain = pd.read_parquet(small_data / "observed/rainfall.parquet")
    G, _ = gauge_matrix(rain, 2023, city.gauge_ids)
    t = G.shape[0] // 2
    G2 = G.copy()
    rng = np.random.default_rng(0)
    G2[t + 1:] = rng.gamma(1.0, 5.0, G2[t + 1:].shape)       # wildly different future
    G2[t + 1: t + 20, 0] = np.nan
    a, b = dynamic_features(G, city), dynamic_features(G2, city)
    for k in DYNAMIC_FEATURES:
        np.testing.assert_array_equal(a[k][: t + 1], b[k][: t + 1], err_msg=k)
    # and the truncated history gives identical features too (online == batch)
    c = dynamic_features(G[: t + 1], city)
    for k in DYNAMIC_FEATURES:
        np.testing.assert_allclose(a[k][: t + 1], c[k], rtol=1e-5, atol=1e-4, err_msg=k)


def test_labels_look_only_forward():
    flooded = np.zeros((20, 1), dtype=bool)
    flooded[10, 0] = True
    y, valid = make_labels(flooded, horizon=8)
    assert len(valid) == 12
    # positive exactly for t in [2, 9]; t = 10 (flooded *now*) is not a positive
    assert np.flatnonzero(y[:, 0]).tolist() == list(range(2, 10))


def test_no_ground_truth_in_features():
    banned = {"flooded", "water_depth", "label", "y", "flood"}
    assert not banned & set(FEATURES)
