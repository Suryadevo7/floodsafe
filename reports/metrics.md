### Test season 2025 (23,782,528 segment-steps, 0.82% positive)

| Model | Precision | Recall | PR-AUC | F2 | Event recall | Mean lead time (min) | Underpass recall |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.213 | 0.903 | 0.728 | 0.549 | 0.994 | 88.6 | 0.914 |
| Baseline rule | 0.219 | 0.247 | 0.183 | 0.241 | 0.498 | 66.1 | 0.213 |

LightGBM threshold trade-off (thresholds chosen on validation season):

| Validation recall target | Threshold | Test precision | Test recall | Event recall | Mean lead (min) |
|---|---|---|---|---|---|
| 0.70 | 0.2299 | 0.622 | 0.701 | 0.897 | 51.2 |
| 0.80 | 0.0982 | 0.462 | 0.794 | 0.959 | 63.8 |
| 0.90 | 0.0199 | 0.213 | 0.903 | 0.994 | 88.6 |
| 0.95 | 0.0046 | 0.089 | 0.954 | 0.998 | 104.1 |
