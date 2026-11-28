"""Central configuration: seeds, sizes, paths. No wall-clock values anywhere."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("FLOODSAFE_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("FLOODSAFE_DATA", ROOT / "data"))
MODEL_DIR = Path(os.environ.get("FLOODSAFE_MODELS", ROOT / "models"))
REPORT_DIR = Path(os.environ.get("FLOODSAFE_REPORTS", ROOT / "reports"))
LOG_DIR = Path(os.environ.get("FLOODSAFE_LOGS", ROOT / "logs"))

SEED = 42

# City
GRID_W, GRID_H = 26, 20          # intersections -> ~2,000 road segments
N_ZONES = 10
N_GAUGES = 12
CELL_M = 250.0                    # metres between intersections

# Rainfall: 3 monsoon seasons (Jun 1 - Sep 30), 15-minute steps.
SEASONS = [2023, 2024, 2025]
SEASON_START = "06-01"
SEASON_DAYS = 122
STEP_MIN = 15
STEPS_PER_HOUR = 60 // STEP_MIN

# Target
HORIZON_STEPS = 8                 # 2 hours ahead

# Split by season
TRAIN_SEASONS = [2023]
VALID_SEASONS = [2024]
TEST_SEASONS = [2025]

# Routing
RISK_PENALTY_MIN = 30.0           # minutes of penalty per unit risk, scaled by edge time
RISK_BLOCK = 0.5                  # block edges whose risk is above this

TARGET_RECALL = 0.90
