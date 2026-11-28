"""DuckDB storage: a single analytical database over the generated parquet files,
plus the prediction log written by the API."""
from __future__ import annotations

from pathlib import Path

import duckdb

from .config import DATA_DIR

TABLES = {
    "segments": "city/segments.parquet",
    "nodes": "city/nodes.parquet",
    "gauges": "city/gauges.parquet",
    "rainfall_observed": "observed/rainfall.parquet",
}
# ground truth is kept in a separate database so nothing downstream reads it by accident
GT_TABLES = {
    "flood": "ground_truth/flood.parquet",
    "rain_true": "ground_truth/rain_true.parquet",
    "sensor_faults": "ground_truth/sensor_faults.parquet",
}


def build_duckdb(data_dir: Path = DATA_DIR) -> None:
    data_dir = Path(data_dir)
    for db_name, tables in (("floodsafe.duckdb", TABLES), ("ground_truth.duckdb", GT_TABLES)):
        path = data_dir / db_name
        path.unlink(missing_ok=True)
        with duckdb.connect(str(path)) as con:
            for name, rel in tables.items():
                con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet(?)", [str(data_dir / rel)])
                n = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                print(f"{db_name}:{name:<18} {n:>10,} rows")


def connect(data_dir: Path = DATA_DIR, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(Path(data_dir) / "floodsafe.duckdb"), read_only=read_only)
