"""
Local Reproducible Uber TLC Star-Schema ETL & Data Quality Pipeline (`src/etl_pipeline.py`).

Upgrades the original Mage/BigQuery scripts to run 100% locally with:
1. Data Quality profiling & persisted quarantine (`data/warehouse/quarantine_trips.parquet`).
2. Normalized Star Schema (`datetime_dim` hourly, quantized 4-dec `location_dim`,
   numeric `trip_distance` directly on `fact_table`, `validate="many_to_one"`).
3. Columnar Apache Parquet export (`data/warehouse/*.parquet`).
4. Robust analytical KPIs (Median, IQR, P95, Totals, Hourly Demand, Payment & Rate breakdowns).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _load_mage_module(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, PROJECT_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("mage_ai", type(sys)("mage_ai"))
    sys.modules.setdefault("mage_ai.data_preparation", type(sys)("mage_ai.data_preparation"))
    dec_mod = type(sys)("mage_ai.data_preparation.decorators")
    dec_mod.data_loader = lambda fn: fn
    dec_mod.transformer = lambda fn: fn
    dec_mod.data_exporter = lambda fn: fn
    dec_mod.test = lambda fn: fn
    sys.modules["mage_ai.data_preparation.decorators"] = dec_mod
    spec.loader.exec_module(mod)
    return mod


def _robust_stats(series: pd.Series) -> Dict[str, float]:
    q25, med, q75 = np.percentile(series.to_numpy(dtype=float), [25.0, 50.0, 75.0])
    return {
        "median": round(float(med), 2),
        "iqr": round(float(q75 - q25), 2),
        "mean": round(float(series.mean()), 2),
        "p95": round(float(np.percentile(series.to_numpy(dtype=float), 95.0)), 2),
    }


def run_local_etl(
    input_csv: Path = DATA_DIR / "uber_data.csv",
    export_parquet: bool = True,
) -> Dict[str, Any]:
    WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(input_csv)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    transform_mod = _load_mage_module("mage-files/transform.py", "uber_transform")
    star_schema = transform_mod.transform(raw_df)
    fact = star_schema["fact_table"]
    quarantine = star_schema["quarantine_trips"]

    rejection_counts = (
        quarantine["rejection_reason"].value_counts().to_dict()
        if not quarantine.empty
        else {}
    )
    dq_summary = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(fact)),
        "quarantined_rows": int(len(quarantine)),
        "pass_rate_pct": round((len(fact) / max(1, len(raw_df))) * 100.0, 2),
        "rejection_reasons": {str(k): int(v) for k, v in rejection_counts.items()},
        "dimension_row_counts": {
            k: int(len(v))
            for k, v in star_schema.items()
            if k not in {"fact_table", "quarantine_trips"}
        },
    }

    if export_parquet:
        old_degenerate = WAREHOUSE_DIR / "trip_distance_dim.parquet"
        if old_degenerate.exists():
            old_degenerate.unlink()
        for tbl_name, tbl_df in star_schema.items():
            tbl_df.to_parquet(WAREHOUSE_DIR / f"{tbl_name}.parquet", index=False)

    # Analytical Mart (joining normalized Fact + Dims)
    analytics_df = (
        fact.merge(star_schema["datetime_dim"], on="datetime_id", validate="many_to_one")
        .merge(star_schema["passenger_count_dim"], on="passenger_count_id", validate="many_to_one")
        .merge(star_schema["pickup_location_dim"], on="pickup_location_id", validate="many_to_one")
        .merge(star_schema["payment_type_dim"], on="payment_type_id", validate="many_to_one")
        .merge(star_schema["rate_code_dim"], on="rate_code_id", validate="many_to_one")
    )

    if export_parquet:
        analytics_df.to_parquet(WAREHOUSE_DIR / "tbl_analytics.parquet", index=False)

    by_payment = (
        analytics_df.groupby("payment_type_name")
        .agg(
            trips=("trip_id", "count"),
            total_revenue_usd=("total_amount", "sum"),
            median_fare_usd=("fare_amount", "median"),
            median_tip_pct=("tip_pct", "median"),
        )
        .reset_index()
        .sort_values("trips", ascending=False)
        .round(2)
        .to_dict("records")
    )

    by_hour = (
        analytics_df.groupby("pick_hour")
        .agg(
            trips=("trip_id", "count"),
            total_revenue_usd=("total_amount", "sum"),
            median_revenue_usd=("total_amount", "median"),
        )
        .reset_index()
        .sort_values("pick_hour")
        .round(2)
        .to_dict("records")
    )

    by_rate = (
        analytics_df.groupby("rate_code_name")
        .agg(
            trips=("trip_id", "count"),
            total_revenue_usd=("total_amount", "sum"),
            median_distance_mi=("trip_distance", "median"),
        )
        .reset_index()
        .sort_values("trips", ascending=False)
        .round(2)
        .to_dict("records")
    )

    summary = {
        "data_quality": dq_summary,
        "kpis": {
            "total_revenue_usd": round(float(analytics_df["total_amount"].sum()), 2),
            "total_tips_usd": round(float(analytics_df["tip_amount"].sum()), 2),
            "fare_amount_stats": _robust_stats(analytics_df["fare_amount"]),
            "trip_distance_stats": _robust_stats(analytics_df["trip_distance"]),
            "trip_duration_min_stats": _robust_stats(analytics_df["trip_duration_min"]),
        },
        "by_payment_type": by_payment,
        "by_pickup_hour": by_hour,
        "by_rate_code": by_rate,
    }

    with open(REPORTS_DIR / "analytics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_local_etl(export_parquet=True)
    print(json.dumps(res["data_quality"], indent=2))
    print("KPIs:", json.dumps(res["kpis"], indent=2))
