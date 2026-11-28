"""Time-based split by monsoon season. No random row-level splitting anywhere."""
from __future__ import annotations

import pandas as pd

from .config import DEFAULT_SPLIT, SplitConfig


def season_split(available: list[int], cfg: SplitConfig = DEFAULT_SPLIT) -> dict[str, list[int]]:
    split = {"train": list(cfg.train), "valid": list(cfg.valid), "test": list(cfg.test)}
    check_split(split, available)
    return split


def check_split(split: dict[str, list[int]], available: list[int] | None = None) -> None:
    tr, va, te = set(split["train"]), set(split["valid"]), set(split["test"])
    if tr & va or tr & te or va & te:
        raise ValueError(f"seasons overlap between splits: {split}")
    if not (max(tr) < min(va) <= max(va) < min(te)):
        raise ValueError(f"splits must be ordered in time train < valid < test: {split}")
    if available is not None and not (tr | va | te) <= set(available):
        raise ValueError(f"split references seasons not in data: {split} vs {available}")


def check_time_order(train_ts: pd.Series, valid_ts: pd.Series, test_ts: pd.Series) -> None:
    """Every training timestamp precedes every validation timestamp, etc."""
    if not (train_ts.max() < valid_ts.min() and valid_ts.max() < test_ts.min()):
        raise ValueError("time order violated between splits")
