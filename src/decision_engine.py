"""
Prescriptive Fleet Dispatch & Yield Decision Engine (`src/decision_engine.py`).

Uses the ML fare/tip models (`models/uber_dsa_models.joblib`) and hourly spatial-temporal
metrics to prescribe optimal dispatch strategies (`AIRPORT_PREMIUM_QUEUE`,
`HIGH_YIELD_SURGE_ZONE`, `STANDARD_CRUISE`) with conformal `[P05, P95]` bounds.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
WAREHOUSE_DIR = PROJECT_ROOT / "data" / "warehouse"
ARTIFACT_PATH = MODELS_DIR / "uber_dsa_models.joblib"


@dataclass
class DispatchRecommendation:
    pick_hour: int
    rate_code_id: int
    trip_distance_mi: float
    predicted_total_usd: float
    fare_p05_usd: float
    fare_p95_usd: float
    high_tip_probability: float
    expected_revenue_per_mile: float
    dispatch_action: str
    rationale: List[str]


class UberFleetDecisionEngine:
    """Prescriptive Decision Support Engine for Uber TLC fleet allocation."""

    def __init__(self, artifact_path: Path = ARTIFACT_PATH) -> None:
        if not artifact_path.exists():
            from src.ds_modeling import train_dsa_models
            train_dsa_models()
        self.bundle = joblib.load(artifact_path)
        self.fare_reg = self.bundle["fare_regressor"]
        self.tip_clf = self.bundle["tip_classifier"]
        self.feature_cols = self.bundle["feature_cols"]
        self.q90 = float(self.bundle["conformal_q90_usd"])

    def prescribe_trip_dispatch(
        self,
        pick_hour: int,
        pick_weekday: int = 2,
        passenger_count: int = 1,
        trip_distance_mi: float = 2.5,
        trip_duration_min: float = 14.0,
        rate_code_id: int = 0,
        payment_type_id: int = 0,
        pickup_latitude: float = 40.7580,
        pickup_longitude: float = -73.9855,
    ) -> DispatchRecommendation:
        is_weekend = int(pick_weekday >= 5)
        x = np.array(
            [
                [
                    pick_hour,
                    pick_weekday,
                    is_weekend,
                    passenger_count,
                    trip_distance_mi,
                    trip_duration_min,
                    rate_code_id,
                    payment_type_id,
                    pickup_latitude,
                    pickup_longitude,
                ]
            ],
            dtype=float,
        )
        pred_total = float(max(2.5, self.fare_reg.predict(x)[0]))
        p05 = float(max(2.5, pred_total - self.q90))
        p95 = float(pred_total + self.q90)
        tip_prob = float(self.tip_clf.predict_proba(x)[0, 1])
        rev_per_mile = pred_total / max(0.2, trip_distance_mi)

        if rate_code_id in {1, 2} or pred_total >= 40.0:
            action = "AIRPORT_PREMIUM_QUEUE"
        elif tip_prob >= 0.55 and rev_per_mile >= 5.0:
            action = "HIGH_YIELD_SURGE_ZONE"
        else:
            action = "STANDARD_CRUISE"

        rationale = [
            f"PREDICTED_TOTAL=${pred_total:.2f} (90% CI: [${p05:.2f}, ${p95:.2f}])",
            f"HIGH_TIP_PROB={tip_prob:.1%}",
            f"YIELD_PER_MILE=${rev_per_mile:.2f}/mi",
        ]

        return DispatchRecommendation(
            pick_hour=pick_hour,
            rate_code_id=rate_code_id,
            trip_distance_mi=round(trip_distance_mi, 2),
            predicted_total_usd=round(pred_total, 2),
            fare_p05_usd=round(p05, 2),
            fare_p95_usd=round(p95, 2),
            high_tip_probability=round(tip_prob, 4),
            expected_revenue_per_mile=round(rev_per_mile, 2),
            dispatch_action=action,
            rationale=rationale,
        )

    def summarize_hourly_dispatch_policy(self) -> Dict[str, Any]:
        """Aggregate hourly fleet strategy over the clean warehouse."""
        mart = pd.read_parquet(WAREHOUSE_DIR / "tbl_analytics.parquet")
        hourly = (
            mart.groupby("pick_hour")
            .agg(
                trips=("trip_id", "count"),
                median_total_usd=("total_amount", "median"),
                median_rev_per_mile=("revenue_per_mile", "median"),
                high_tip_share_pct=("tip_pct", lambda s: float((s >= 15.0).mean() * 100.0)),
            )
            .reset_index()
            .round(2)
        )
        hourly["recommended_strategy"] = np.where(
            hourly["median_rev_per_mile"] >= 6.5,
            "HIGH_YIELD_SURGE_ZONE",
            "STANDARD_CRUISE",
        )
        out = {
            "total_clean_trips": int(len(mart)),
            "hourly_policy": hourly.to_dict("records"),
        }
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(REPORTS_DIR / "dispatch_policy_summary.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        return out


if __name__ == "__main__":
    eng = UberFleetDecisionEngine()
    print(json.dumps(asdict(eng.prescribe_trip_dispatch(pick_hour=18, trip_distance_mi=4.2, trip_duration_min=18.0)), indent=2))
    pol = eng.summarize_hourly_dispatch_policy()
    print("Hourly policy hours:", len(pol["hourly_policy"]))
