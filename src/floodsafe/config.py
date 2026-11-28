"""Central configuration: seeds, sizes, paths. No wall-clock values anywhere."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("FLOODSAFE_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("FLOODSAFE_DATA", ROOT / "data"))
MODEL_DIR = Path(os.environ.get("FLOODSAFE_MODELS", ROOT / "models"))
REPORT_DIR = Path(os.environ.get("FLOODSAFE_REPORTS", ROOT / "reports"))
LOG_DIR = Path(os.environ.get("FLOODSAFE_LOGS", ROOT / "logs"))

STEP_MIN = 15
STEPS_PER_HOUR = 60 // STEP_MIN
HORIZON_STEPS = 8                 # target horizon: next 2 hours
HISTORY_STEPS = 96                # 24 h of history needed to build features


@dataclass(frozen=True)
class SimConfig:
    """Everything that determines the synthetic world. Same config -> same data."""
    seed: int = 42
    grid_w: int = 36              # intersections along x
    grid_h: int = 30              # intersections along y  -> ~2,000 segments
    cell_m: float = 250.0         # metres between intersections
    drop_frac: float = 0.03       # fraction of grid edges removed (irregular network)
    n_zones: int = 10
    n_gauges: int = 12
    seasons: tuple[int, ...] = (2023, 2024, 2025)
    season_start: str = "06-01"   # monsoon: June 1 ...
    season_days: int = 122        # ... to Sept 30
    origin_lat: float = 18.95     # arbitrary placement for map display
    origin_lon: float = 72.83


@dataclass(frozen=True)
class SplitConfig:
    train: tuple[int, ...] = (2023,)
    valid: tuple[int, ...] = (2024,)
    test: tuple[int, ...] = (2025,)


@dataclass(frozen=True)
class RouteConfig:
    penalty_min: float = 20.0     # minutes added per unit of predicted risk
    block_risk: float = 0.5       # segments with risk above this are not routable
    speeds_kmh: dict = field(default_factory=lambda: {"arterial": 40.0, "collector": 30.0, "local": 20.0})


TARGET_RECALL = 0.90
DEFAULT_SIM = SimConfig()
DEFAULT_SPLIT = SplitConfig()
DEFAULT_ROUTE = RouteConfig()
