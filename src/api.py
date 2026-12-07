"""
FastAPI Microservice for the Uber TLC Data Science Application (`src/api.py`).

Exposes:
- `GET /health`: Model & warehouse readiness.
- `GET /dashboard`: Serves the standalone HTML5 DSA Dashboard.
- `POST /predict-fare-tip`: Predicts total fare with 90% conformal interval `[P05, P95]`
  and high-tip propensity.
- `POST /dispatch/recommend`: Prescriptive fleet dispatch recommendation.
- `GET /monitoring/drift`: Population Stability Index (PSI) drift check across key features.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard import DASHBOARD_HTML, generate_uber_dashboard
from src.decision_engine import UberFleetDecisionEngine
from src.etl_pipeline import WAREHOUSE_DIR

app = FastAPI(
    title="Uber TLC Data Science & Decision Support API (DSA)",
    description="Predictive Fare/Tip Modeling (Conformal 90% CI), Fleet Dispatch Optimization & PSI Drift Monitoring.",
)


class TripFeaturesRequest(BaseModel):
    pick_hour: int = Field(default=18, ge=0, le=23)
    pick_weekday: int = Field(default=2, ge=0, le=6)
    passenger_count: int = Field(default=1, ge=1, le=6)
    trip_distance_mi: float = Field(default=2.5, gt=0.0)
    trip_duration_min: float = Field(default=14.0, gt=0.0)
    rate_code_id: int = Field(default=0, ge=0)
    payment_type_id: int = Field(default=0, ge=0)
    pickup_latitude: float = Field(default=40.7580)
    pickup_longitude: float = Field(default=-73.9855)


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    eps = 1e-4
    edges = np.unique(np.percentile(expected, np.linspace(0.0, 100.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    exp_pct = np.histogram(expected, bins=edges)[0] / max(1, len(expected))
    act_pct = np.histogram(actual, bins=edges)[0] / max(1, len(actual))
    return float(round(max(0.0, np.sum((act_pct - exp_pct) * np.log((act_pct + eps) / (exp_pct + eps)))), 4))


@app.get("/health")
def health() -> Dict[str, Any]:
    eng = UberFleetDecisionEngine()
    return {
        "status": "HEALTHY",
        "conformal_q90_usd": eng.q90,
        "warehouse_exists": (WAREHOUSE_DIR / "tbl_analytics.parquet").exists(),
    }


@app.get("/dashboard", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    path = generate_uber_dashboard(DASHBOARD_HTML)
    return HTMLResponse(content=path.read_text(encoding="utf-8"), status_code=200)


@app.post("/predict-fare-tip")
@app.post("/dispatch/recommend")
def recommend_dispatch(req: TripFeaturesRequest) -> Dict[str, Any]:
    eng = UberFleetDecisionEngine()
    rec = eng.prescribe_trip_dispatch(
        pick_hour=req.pick_hour,
        pick_weekday=req.pick_weekday,
        passenger_count=req.passenger_count,
        trip_distance_mi=req.trip_distance_mi,
        trip_duration_min=req.trip_duration_min,
        rate_code_id=req.rate_code_id,
        payment_type_id=req.payment_type_id,
        pickup_latitude=req.pickup_latitude,
        pickup_longitude=req.pickup_longitude,
    )
    return asdict(rec)


@app.get("/monitoring/drift")
def monitor_drift() -> Dict[str, Any]:
    mart = pd.read_parquet(WAREHOUSE_DIR / "tbl_analytics.parquet")
    mid = len(mart) // 2
    base_df, cur_df = mart.iloc[:mid], mart.iloc[mid:]
    feats = {}
    overall = "STABLE"
    for col in ["trip_distance", "fare_amount", "trip_duration_min"]:
        psi = _compute_psi(base_df[col].to_numpy(dtype=float), cur_df[col].to_numpy(dtype=float))
        status = "CRITICAL_DRIFT" if psi >= 0.25 else ("MODERATE_DRIFT" if psi >= 0.10 else "STABLE")
        if status == "CRITICAL_DRIFT":
            overall = "CRITICAL_DRIFT"
        elif status == "MODERATE_DRIFT" and overall == "STABLE":
            overall = "MODERATE_DRIFT"
        feats[col] = {"psi": psi, "status": status}
    return {"overall_status": overall, "features": feats}
