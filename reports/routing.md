| Strategy | Trips hitting a flooded segment | Mean travel time (min) | Mean extra time vs shortest (min) | Mean extra time (%) | No safe route found |
|---|---|---|---|---|---|
| Shortest path (time only) | 57.1% | 10.46 | 0.00 | 0.0% | 0.0% |
| Avoid baseline-rule alerts | 55.5% | 12.02 | 1.57 | 16.9% | 9.4% |
| FloodSafe route (LightGBM risk) | 19.2% | 14.39 | 3.93 | 38.4% | 11.5% |

Trips where a safe route exists (1770): shortest path hits flood in 51.6%, FloodSafe route in 9.5%.

Block-cutoff sweep (penalty 20 min per unit risk):

| Block risk above | Trips hitting flood | Mean extra time (min) | No safe route |
|---|---|---|---|
| 0.20 | 18.8% | 4.43 | 19.4% |
| 0.35 | 18.9% | 4.11 | 13.5% |
| 0.50 | 19.2% | 3.93 | 11.5% |
| 0.70 | 19.5% | 3.76 | 10.3% |
| 0.90 | 19.8% | 3.64 | 7.5% |
