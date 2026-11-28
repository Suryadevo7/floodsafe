# FloodSafe

**Predict which roads will be waterlogged in the next 2 hours, from live rainfall, and route people around them.**

![Live risk map](docs/screenshots/01_live_map.png)

## The problem
In a monsoon city, a heavy evening downpour can fill an underpass in under an hour. Drivers keep following their navigation app into it, because the app knows about traffic but not about water. Waterlogging isn't random, though. It happens where rain intensity over the last few hours exceeds what the drains can carry, in low-lying spots, and downstream of higher ground that sheds its runoff. The city also has rain gauges that report every 15 minutes, with all the usual problems: dead sensors, stuck sensors, gaps.

FloodSafe turns those gauge readings into a **per-road-segment flood risk for the next 2 hours**, and uses that risk to suggest **safer routes**.

> All data in this project is synthetic and deterministic (seeded, never reads the clock). The numbers below show the system recovering a hidden waterlogging rule; they are not real-world accuracy. See the [model card](MODEL_CARD.md).

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (make all)"]
        GEN["generate.py<br/>synthetic city, 3 monsoon seasons,<br/>hidden flood physics, sensor faults"]
        OBS[("observed/<br/>gauge readings")]
        GT[("ground_truth/<br/>flood labels")]
        DB[("DuckDB<br/>floodsafe.duckdb")]
        FEAT["features.py<br/>causal rolling rain, saturation,<br/>upstream runoff, IDW over live gauges"]
        TRAIN["train.py<br/>LightGBM, season split,<br/>threshold @ 90% recall"]
        EVAL["evaluate.py · routing_eval.py<br/>vs baseline, lead time,<br/>safe vs shortest trips"]
        MON["monitoring.py<br/>PSI reference, gauge alerts"]
        GEN --> OBS & GT
        OBS --> DB
        OBS --> FEAT --> TRAIN --> EVAL
        GT -. labels only .-> TRAIN & EVAL
        OBS --> MON
    end
    subgraph Online["Online (docker compose up)"]
        SIM["simulate.py<br/>replays a test storm"] -- "POST /rainfall" --> API
        API["FastAPI<br/>26 h buffer → features → risk<br/>/risk /route /health /monitoring"]
        LOG[("logs/predictions.duckdb<br/>every prediction")]
        DASH["Streamlit dashboard<br/>map · routes · underpasses · metrics"]
        API --> LOG
        DASH -- "GET /risk /route ..." --> API
    end
    TRAIN -- "lgbm.txt + threshold" --> API
    MON -- "drift reference" --> API
```

## One-command run

```bash
# local (tested with Python 3.13)
python -m venv .venv && . .venv/bin/activate
make setup && make all          # generate -> train -> evaluate -> monitor -> test  (~3 min, 4 cores)

make serve                      # terminal 1: API on :8000
make simulate                   # terminal 2: stream a test-season storm into the API
make dashboard                  # terminal 3: dashboard on :8501

# or with Docker: the image generates data and trains the model at build time
docker compose up --build                       # API :8000 + dashboard :8501
docker compose --profile demo up --build        # ... plus the storm simulator
```

| Make target | What it does |
|---|---|
| `setup` | install pinned requirements |
| `generate` | build the synthetic city, rainfall, ground truth, DuckDB |
| `train` | train LightGBM on 2023, pick threshold and baseline on 2024 |
| `evaluate` | test-season metrics, routing comparison, drift + gauge report |
| `serve` / `simulate` / `dashboard` | API, live storm replay, Streamlit UI |
| `test` | pytest suite (40 tests, ~10 s, uses a small synthetic city) |
| `all` | generate, train, evaluate, test |

## Results
All tables below are copied from `reports/metrics.md` and `reports/routing.md`, produced by `make all`. The whole pipeline was also re-run inside the Docker build and gave identical numbers.

### Synthetic world
| Season | Role | Storms | Cloudbursts | Mean gauge rain (mm) | Flooded segment-steps | Segments ever flooded |
|---|---|---|---|---|---|---|
| 2023 | train | 106 | 2 | 2,977 | 1.26% | 2,016 / 2,032 |
| 2024 | validation | 71 | 4 | 2,011 | 0.43% | 1,173 / 2,032 |
| 2025 | test | 91 | 7 | 2,391 | 0.61% | 1,584 / 2,032 |

2,032 road segments · 10 zones · 52 underpasses · 12 gauges · ~3% of gauge readings missing, plus stuck sensors.

### Model vs baseline (test season 2025, 23.8 M segment-steps, 0.82% positive)

| Model | Precision | Recall | PR-AUC | F2 | Event recall | Mean lead time (min) | Underpass recall |
|---|---|---|---|---|---|---|---|
| **LightGBM** | 0.213 | **0.903** | **0.728** | **0.549** | **0.994** | **88.6** | **0.914** |
| Baseline rule | 0.219 | 0.247 | 0.183 | 0.241 | 0.498 | 66.1 | 0.213 |

Baseline rule: `rain_1h > 3.5 mm AND elevation in the lowest 20%` (cut-off tuned on the validation season).
**Event recall:** share of flood onsets with an alert in the 2 h before. **Lead time:** minutes from the first such alert to onset.

Threshold trade-off. Thresholds were chosen on the validation season, then applied to test:

| Validation recall target | Threshold | Test precision | Test recall | Event recall | Mean lead (min) |
|---|---|---|---|---|---|
| 0.70 | 0.2299 | 0.622 | 0.701 | 0.897 | 51.2 |
| 0.80 | 0.0982 | 0.462 | 0.794 | 0.959 | 63.8 |
| **0.90 (deployed)** | **0.0199** | **0.213** | **0.903** | **0.994** | **88.6** |
| 0.95 | 0.0046 | 0.089 | 0.954 | 0.998 | 104.1 |

At the 0.70 row LightGBM raises alerts on exactly the same share of segment-steps as the baseline (0.92%). With the same alert budget it has 2.8× the precision (0.622 vs 0.219) and 2.8× the recall (0.701 vs 0.247).

### Safe route vs shortest route (2,000 trips at 40 storm moments in the test season)
Each trip starts at a storm moment. Every segment is checked against the **true** flood state in the 15-minute step when the car would actually be on it.

| Strategy | Trips hitting a flooded segment | Mean travel time (min) | Mean extra time vs shortest (min) | Mean extra time (%) | No safe route found |
|---|---|---|---|---|---|
| Shortest path (time only) | 57.1% | 10.46 | 0.00 | 0.0% | 0.0% |
| Avoid baseline-rule alerts | 55.5% | 12.02 | 1.57 | 16.9% | 9.4% |
| **FloodSafe route (LightGBM risk)** | **19.2%** | 14.39 | 3.93 | 38.4% | 11.5% |

- **Trips where a safe route exists (1,770):** the shortest path hits flood in 51.6% of them, the FloodSafe route in 9.5%.
- **Trips where the shortest path hits flood (1,143):** the FloodSafe route avoids it in 66.7%.
- **Trips with no safe route (11.5%):** usually the origin or destination is itself inside a flooding area. The API reports `no_safe_route` and returns the least-risk path, rather than claiming the trip is safe.

The storm moments are deliberately severe (≥ 3% of the city flooding within 2 h), which is why even the shortest paths hit water so often.

Block-cutoff sweep (penalty 20 min per unit of risk):

| Block risk above | Trips hitting flood | Mean extra time (min) | No safe route |
|---|---|---|---|
| 0.20 | 18.8% | 4.43 | 19.4% |
| 0.35 | 18.9% | 4.11 | 13.5% |
| **0.50 (deployed)** | 19.2% | 3.93 | 11.5% |
| 0.70 | 19.5% | 3.76 | 10.3% |
| 0.90 | 19.8% | 3.64 | 7.5% |

### Monitoring
PSI of gauge-level rainfall features against the training season (all stable, < 0.1, as expected from one generator):

| Feature | 2024 | 2025 |
|---|---|---|
| rain_15m | 0.006 | 0.002 |
| rain_1h | 0.009 | 0.003 |
| rain_3h | 0.017 | 0.005 |
| rain_6h | 0.020 | 0.005 |
| rain_24h | 0.058 | 0.047 |

**Gauge alerts replayed over the test season:** 42 stale-gauge episodes (858 gauge-hours offline) and 1 stuck-sensor episode. Most injected "stuck" faults freeze a gauge at 0 mm during dry weather, which can't be detected and does no harm. The stuck-sensor rule fires when a gauge repeats a non-zero value for 2 h, or reads 0 for 1 h while other gauges average > 1.5 mm per 15 min. In 2024 it caught the stuck episodes that hid 26 mm and 71 mm of real rain. It missed stuck-at-0 episodes during light rain (≤ 14 mm over many hours).

## Screenshots
| | |
|---|---|
| ![map](docs/screenshots/01_live_map.png) Live risk map during a replayed storm | ![route](docs/screenshots/02_route_planner.png) Safe (blue) vs shortest (purple) route |
| ![underpasses](docs/screenshots/03_underpasses.png) Underpasses ranked by risk | ![metrics](docs/screenshots/04_model_metrics.png) Model metrics and feature importance |

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/rainfall` | One 15-min step of gauge readings `{"timestamp": "...", "readings": [{"gauge_id": "G00", "rain_mm": 3.2}, ...]}`. Validated: 15-min grid, 0–250 mm, known and unique gauges. Absent or `null` gauges are treated as missing. |
| GET | `/risk?min_risk=` | GeoJSON `FeatureCollection` of segments with risk and level (`low` / `warning` / `blocked`) |
| GET | `/route?from=&to=` | Safe and shortest routes (node id or `lat,lon`), with travel time, max/mean risk and blocked-segment count |
| GET | `/health` | Model status, buffer, gauges reporting, stale/stuck gauge alerts |
| GET | `/monitoring` | Live PSI vs the training season, gauge status |
| GET | `/underpasses`, `/metrics` | Dashboard helpers |

Every prediction (step, segment, risk, alert, gauges reporting, model version) is written to `logs/predictions.duckdb`, with one log line per step.

## Design decisions
- **Season-based split, never random.** Train on 2023, tune on 2024, report on 2025. Neighbouring 15-minute rows are nearly identical, so a random split would leak storms between train and test and inflate every metric. Tests check that seasons don't overlap, that time ordering holds, and that features are causal: scrambling all rain after *t* leaves every feature at ≤ *t* unchanged.
- **One feature function for batch and live.** The API feeds its 26 h rolling buffer through the same `dynamic_features` code used for training. A test streams 106 steps through the API and checks the predictions match offline batch scoring.
- **Label = "flooded at any point in the next 2 h".** This matches the user's question ("will this road be under water on my trip?"). Rows whose 2 h horizon runs past the season's end are dropped.
- **Tuned for recall.** Missing a flooded underpass can trap people; a false alarm costs a short detour. The deployed threshold catches 90% of flooded segment-steps and 99.4% of flood events, warning 88.6 min ahead on average. The cost is low precision (0.21), which routing absorbs because risk only raises edge costs. Stricter thresholds are documented for notification use cases.
- **Routing cost = travel time + 20 min × risk, and block segments with risk > 0.5.** The penalty makes the router prefer slightly longer dry roads. The hard block guarantees the safe route never uses a segment the model thinks is more likely flooded than not (tested). When blocking disconnects the trip, the API says so explicitly.
- **Missing gauges.** Inverse-distance weighting renormalises over the gauges that reported at each step. Stuck sensors are detected causally and treated as missing. The model also sees `gauges_available` and `nearest_gauge_km`, so it can be less confident when coverage is poor.
- **Negative subsampling with weights.** Floods are under 1% of rows. Keeping 10% of negatives (weight 10) cuts training to 2.7 M rows and about 85 s, while keeping probabilities on the original scale.
- **Ground truth kept apart.** The flood labels and true rainfall live in `data/ground_truth/` and a separate DuckDB file. The API and dashboard never read them; only training labels and evaluation do.
- **DuckDB** holds the observed data (`floodsafe.duckdb`) and the prediction log. That gives one-file analytics with no server to run.

## Limitations
- **Synthetic data.** The model is learning a rule I wrote, so these metrics are an upper bound on what's learnable, not evidence of real-world skill.
- **Real use requires real drain-capacity and elevation data.** Drain condition (silting, blockage) and underpass depth dominate real waterlogging, and none of it is in public datasets.
- **No rain forecast input.** A flood caused by rain that hasn't started yet can't be predicted. Adding radar nowcasts is the obvious next step.
- Upstream runoff is modelled one neighbour deep. Real flow follows drains and terrain much further.
- Low precision at the deployed threshold: a citywide alert list would be long.
- Docker in this environment: the image was built and run here with one sandbox-only change. The network blocks `deb.debian.org`, so the `apt-get install libgomp1` line was swapped for a copy of the same library. Every other line, including data generation and training, ran unchanged. The GitHub Actions workflow builds the unmodified Dockerfile, apt line included, and it passes there: the image builds, trains the model and serves a healthy API.

## Using real data later
| Synthetic piece | Real replacement |
|---|---|
| Gauge rainfall | **IMD** automatic weather station / rain-gauge network, municipal gauges (e.g. city disaster-management portals), **IMD Doppler radar** or GPM IMERG for spatial coverage and nowcasts |
| Road network | **OpenStreetMap** via `osmnx` (edges → segments, `highway` tag → road type, `tunnel`/`bridge`/`layer` tags → underpasses) |
| Elevation and slope | **SRTM / Copernicus GLO-30 DEM** to start, then city LiDAR for underpass depth; derive upstream neighbours with flow-direction (D8) routing |
| Water bodies | OSM `natural=water` / `waterway`, plus municipal stormwater-drain maps |
| Drain capacity | Municipal stormwater-drain design and maintenance records (the hardest and most important input) |
| Flood labels | Traffic-police waterlogging logs, municipal complaint data, citizen reports, CCTV, social-media geotags. These replace `ground_truth/` and would need careful de-biasing (reports cluster where people are). |

The pipeline would mostly stay the same. `generate.py` gets replaced by loaders that write the same `city/*.parquet` and `observed/rainfall.parquet` schemas, and labels come from the incident data.

## Repository layout
```
src/floodsafe/   generate · features · split · train · evaluate · metrics · model
                 routing · routing_eval · monitoring · api · simulate · store · config
dashboard/app.py Streamlit UI (talks to the API only)
tests/           determinism, leakage, model-beats-baseline, routing, API, monitoring
reports/         metrics.md/json, routing.md/json, monitoring.json (from the last run)
models/          model_meta.json (threshold, features, validation metrics); lgbm.txt is built by `make train`
MODEL_CARD.md    purpose, data, metrics, limitations
```

## License
MIT
