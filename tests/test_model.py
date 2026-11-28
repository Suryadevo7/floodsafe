def test_small_world_has_floods(small_model):
    r = small_model["results"]["2025"]
    assert r["positive_rate"] > 0.001


def test_model_beats_baseline(small_model):
    r = small_model["results"]["2025"]
    m, b = r["lightgbm"], r["baseline"]
    assert m["pr_auc"] > b["pr_auc"]
    assert m["f2"] > b["f2"]
    assert m["recall"] > b["recall"]


def test_threshold_tuned_for_high_recall(small_model):
    meta = small_model["meta"]
    assert meta["valid_metrics"]["lightgbm"]["recall"] >= 0.89
    assert meta["split"] == {"train": [2023], "valid": [2024], "test": [2025]}


def test_lead_time_reported(small_model):
    m = small_model["results"]["2025"]["lightgbm"]
    assert 0 < m["mean_lead_min"] <= 120
    assert m["events"] > 0
