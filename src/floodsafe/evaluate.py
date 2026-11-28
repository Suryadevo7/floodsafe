"""Evaluate LightGBM vs the rule baseline on the held-out test season(s)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, MODEL_DIR, REPORT_DIR
from .features import City, load_season
from .metrics import binary_metrics, lead_times
from .model import baseline_score, load_model, predict_matrix


def evaluate(data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR, report_dir: Path = REPORT_DIR,
             verbose: bool = True) -> dict:
    data_dir, report_dir = Path(data_dir), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    booster, meta = load_model(model_dir)
    city = City.load(data_dir)
    rain = pd.read_parquet(data_dir / "observed/rainfall.parquet")
    flood = pd.read_parquet(data_dir / "ground_truth/flood.parquet")
    up = city.static["is_underpass"].to_numpy().astype(bool)

    results = {"test_seasons": meta["split"]["test"], "threshold": meta["threshold"],
               "baseline_rule": f"rain_1h > {meta['baseline_rain_1h_mm']} mm AND elevation in lowest 20%"}
    for season in meta["split"]["test"]:
        dyn, y, valid, flooded, ts = load_season(data_dir, season, city, rain, flood)
        P = predict_matrix(booster, dyn, city, valid)
        B = baseline_score(dyn, city, valid)
        a_m = P >= meta["threshold"]
        a_b = B > meta["baseline_rain_1h_mm"]
        res = {}
        for name, alert, score in (("lightgbm", a_m, P), ("baseline", a_b, B)):
            m = binary_metrics(y, alert, score)
            m.update(lead_times(flooded, alert, valid))
            m["underpass_recall"] = binary_metrics(y[:, up], alert[:, up])["recall"]
            res[name] = m
        tradeoff = []
        for r, thr in meta["thresholds_by_valid_recall"].items():
            m = binary_metrics(y, P >= thr)
            m.update(lead_times(flooded, P >= thr, valid))
            tradeoff.append({"valid_recall_target": float(r), "threshold": thr, "precision": m["precision"],
                             "recall": m["recall"], "alert_rate": m["alert_rate"],
                             "event_recall": m["event_recall"], "mean_lead_min": m["mean_lead_min"]})
        res["lightgbm_tradeoff"] = tradeoff
        res["rows"] = int(y.size); res["positive_rate"] = float(y.mean())
        results[str(season)] = res
        np.save(report_dir / f"test_risk_{season}.npy", P.astype(np.float16))
        if verbose:
            print(f"== test season {season}: {y.size:,} segment-steps, positive rate {y.mean():.4f}")
            for name in ("lightgbm", "baseline"):
                m = res[name]
                print(f"{name:>9}: precision={m['precision']:.3f} recall={m['recall']:.3f} "
                      f"PR-AUC={m['pr_auc']:.3f} F2={m['f2']:.3f} alert_rate={m['alert_rate']:.4f} "
                      f"events={m['events']} event_recall={m['event_recall']:.3f} "
                      f"mean_lead={m['mean_lead_min']:.1f}min underpass_recall={m['underpass_recall']:.3f}")
            print(pd.DataFrame(tradeoff).round(4).to_string(index=False))
    (report_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    write_markdown(results, report_dir / "metrics.md")
    return results


def write_markdown(results: dict, path: Path) -> None:
    lines = []
    for season in results["test_seasons"]:
        r = results[str(season)]
        lines += [f"### Test season {season} ({r['rows']:,} segment-steps, {r['positive_rate']:.2%} positive)", "",
                  "| Model | Precision | Recall | PR-AUC | F2 | Event recall | Mean lead time (min) | Underpass recall |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, label in (("lightgbm", "LightGBM"), ("baseline", "Baseline rule")):
            m = r[name]
            lines.append(f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['pr_auc']:.3f} | {m['f2']:.3f} "
                         f"| {m['event_recall']:.3f} | {m['mean_lead_min']:.1f} | {m['underpass_recall']:.3f} |")
        lines += ["", "LightGBM threshold trade-off (thresholds chosen on validation season):", "",
                  "| Validation recall target | Threshold | Test precision | Test recall | Event recall | Mean lead (min) |",
                  "|---|---|---|---|---|---|"]
        for t in r["lightgbm_tradeoff"]:
            lines.append(f"| {t['valid_recall_target']:.2f} | {t['threshold']:.4f} | {t['precision']:.3f} | "
                         f"{t['recall']:.3f} | {t['event_recall']:.3f} | {t['mean_lead_min']:.1f} |")
        lines.append("")
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--models", type=Path, default=MODEL_DIR)
    ap.add_argument("--reports", type=Path, default=REPORT_DIR)
    a = ap.parse_args()
    evaluate(a.data, a.models, a.reports)


if __name__ == "__main__":
    main()
