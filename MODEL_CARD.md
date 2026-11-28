# Model card: FloodSafe waterlogging model

## Purpose
Predict, every 15 minutes, whether each road segment of a city will be **waterlogged at any point in the next 2 hours**, from live rain-gauge readings and static road attributes. The predictions drive (a) warnings for segments and underpasses and (b) flood-aware routing that avoids risky segments.

**Intended use:** a research and demonstration prototype for early warning and routing.
**Not intended for:** real-world traffic or emergency decisions in its current form (see Limitations).

## Model
- **Algorithm:** LightGBM binary classifier (`models/lgbm.txt`), 121 trees (early stopping on the validation season), 63 leaves, learning rate 0.05.
- **Training data:** monsoon season 2023 (all positives plus 10% of negatives, with weight 10 to undo the sampling). 2.72 M rows, 384 k positives.
- **Validation:** season 2024, used for early stopping, the alert threshold and the baseline's rain cut-off.
- **Test:** season 2025, used only for the final report.
- **Alert threshold:** 0.0199, the highest threshold that reaches **90% recall on the validation season**.
- **Baseline for comparison:** `rain_1h > 3.5 mm AND segment elevation in the lowest 20%` (cut-off chosen on validation to maximise F2).

### Features (23)
| Group | Features |
|---|---|
| Rainfall at the segment (IDW of the available gauges) | `rain_15m`, `rain_1h`, `rain_3h`, `rain_6h`, `peak_15m_1h`, `rain_trend_1h` |
| Soil saturation | `soil_saturation` = r24 / (r24 + 50) from the previous 24 h of rain |
| Rain vs drainage | `rain1h_over_drain`, `rain3h_over_drain` |
| Upstream runoff | `upstream_rain_1h`, `upstream_rain_3h` (sum over higher neighbouring segments), `n_upstream` |
| Terrain and road | `elevation`, `elev_pct`, `rel_elev_neighbors`, `slope`, `drain_capacity_mmhr`, `is_underpass`, `near_water`, `road_type_code`, `length_m` |
| Data quality | `gauges_available`, `nearest_gauge_km` |

All dynamic features at time *t* use only readings at or before *t*. Stuck-sensor detection is causal too. A test perturbs the future and asserts that past features do not change. The same code computes features in batch (training) and online (API); a test asserts that streamed predictions equal batch predictions.

Top features by gain: soil_saturation, upstream_rain_3h, rain_6h, elevation, rain_15m, rel_elev_neighbors, drain_capacity_mmhr. `is_underpass` has low gain because the synthetic world gives underpasses a surface 5 m below road grade, so `elevation` already carries that information.

## Data
Entirely **synthetic and deterministic** (seed 42, no system-clock reads), from `src/floodsafe/generate.py`:
- 2,032 road segments, 1,080 intersections, 10 zones, 52 underpasses, 201 segments near water.
- 12 rain gauges and 3 monsoon seasons (Jun 1 – Sep 30) at 15-minute resolution: active/break spells, moving storm cells, cloudbursts (90–160 mm/h), drizzle.
- Sensor faults: about 3% of readings missing (outages from 1 h to 48 h, plus packet loss), and stuck sensors.
- Ground truth comes from a hidden bucket model: runoff × low-elevation amplification + upstream runoff − drain capacity, with soil saturation, backflow near water and noise. It is stored separately from the observed data, in `data/ground_truth/` and `ground_truth.duckdb`.

## Metrics (held-out test season 2025, 23.8 M segment-steps, 0.82% positive)

| Model | Precision | Recall | PR-AUC | Event recall | Mean warning lead time | Underpass recall |
|---|---|---|---|---|---|---|
| LightGBM @ 0.0199 | 0.213 | 0.903 | 0.728 | 0.994 | 88.6 min | 0.914 |
| Baseline rule | 0.219 | 0.247 | 0.183 | 0.498 | 66.1 min | 0.213 |

*Event recall* is the share of flood onsets (segment dry for ≥ 1 h, then flooded) that had an alert in the preceding 2 h. *Lead time* is the time from the earliest such alert to onset.

At the baseline's own alert rate (0.92% of segment-steps), LightGBM reaches precision 0.622 and recall 0.701, against 0.219 / 0.247 for the baseline. The full trade-off is in `reports/metrics.md`.

## Why tuned for high recall
A missed flood can strand a car or bus in an underpass, a safety failure. A false alarm costs a few minutes of detour. Alerts mainly feed routing, where a false positive only raises an edge's cost. So the threshold accepts many false positives (precision 0.21) to catch 90% of flooded segment-steps and 99.4% of flood events. Higher thresholds are documented for uses where alert fatigue matters more (e.g. push notifications).

## Limitations
- **Synthetic data only.** All results measure how well the model recovers a hidden rule I wrote myself, not real hydrology. Real performance is unknown.
- **Needs real inputs before any real use:** surveyed drain capacities and their condition (blockage, silt), high-resolution elevation (LiDAR or a DEM at ≤ 5 m, with underpass depths), a real road graph, gauge or radar rainfall, and **historical waterlogging observations as labels** (traffic police reports, citizen reports, CCTV).
- No rainfall forecast (nowcast) input. Floods caused by rain that hasn't started yet are invisible to the model at prediction time.
- The upstream feature covers only one hop of neighbours. Real drainage networks route water much further.
- Precision at the recall-tuned threshold is low, so a city-wide warning list would be long.
- Train, validation and test seasons come from the same generator, so the PSI drift between seasons is low. Real climate or land-use change would need retraining. Drift monitoring is in place for that.
- Probabilities are roughly calibrated by the inverse-sampling weights but haven't been explicitly checked for calibration.
