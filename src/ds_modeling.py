"""
Predictive Data Science & Conformal Uncertainty Engine (`src/ds_modeling.py`).

Elevates the Uber TLC Lakehouse into a Data Science Application (DSA) with:
1. Zero-Leakage Temporal/Grouped Cross-Validation (`GroupKFold` by `datetime_id` / hour).
2. Fare & Revenue-per-Mile Regression (`HistGradientBoostingRegressor`) with
   Split-Conformal 90% Prediction Intervals (`[P05, P95]`).
3. High-Tip Propensity Classification (`tip_pct >= 15%`) with `HistGradientBoostingClassifier`
   (`OOF ROC-AUC`, `F1`, feature importances).
4. Unsupervised Trip Anomaly Detection (`IsolationForest` on fare, distance, duration).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

FEATURE_COLS = [
    "pick_hour",
    "pick_weekday",
    "is_weekend",
    "passenger_count",
    "trip_distance",
    "trip_duration_min",
    "rate_code_id",
    "payment_type_id",
    "pickup_latitude",
    "pickup_longitude",
]


def train_dsa_models(
    sample_n: int = 25000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train leakage-free ML models on the clean Star-Schema Parquet warehouse."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    mart_path = WAREHOUSE_DIR / "tbl_analytics.parquet"
    if not mart_path.exists():
        from src.etl_pipeline import run_local_etl
        run_local_etl(export_parquet=True)

    df = pd.read_parquet(mart_path)
    if len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=random_state).reset_index(drop=True)

    # Ensure all feature columns exist
    df["is_weekend"] = df["is_weekend"].astype(int)
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y_fare = df["total_amount"].to_numpy(dtype=float)
    y_high_tip = (df["tip_pct"] >= 15.0).astype(int).to_numpy()
    groups = df["datetime_id"].to_numpy()

    n_splits = min(5, max(2, int(df["datetime_id"].nunique())))
    gkf = GroupKFold(n_splits=n_splits)

    oof_fare = np.zeros(len(df), dtype=float)
    oof_tip_prob = np.zeros(len(df), dtype=float)

    for tr_idx, va_idx in gkf.split(X, y_fare, groups=groups):
        reg = HistGradientBoostingRegressor(max_iter=120, max_depth=6, random_state=random_state)
        reg.fit(X[tr_idx], y_fare[tr_idx])
        oof_fare[va_idx] = reg.predict(X[va_idx])

        clf = HistGradientBoostingClassifier(max_iter=120, max_depth=5, random_state=random_state)
        clf.fit(X[tr_idx], y_high_tip[tr_idx])
        oof_tip_prob[va_idx] = clf.predict_proba(X[va_idx])[:, 1]

    # Split-Conformal 90% half-width (alpha = 0.10 -> 90th percentile of |y - y_hat|)
    abs_res = np.abs(y_fare - oof_fare)
    conformal_q90 = float(np.quantile(abs_res, 0.90))
    cov_90 = float(np.mean((y_fare >= oof_fare - conformal_q90) & (y_fare <= oof_fare + conformal_q90)))

    fare_r2 = float(r2_score(y_fare, oof_fare))
    fare_mae = float(mean_absolute_error(y_fare, oof_fare))
    tip_auc = float(roc_auc_score(y_high_tip, oof_tip_prob))
    tip_f1 = float(f1_score(y_high_tip, (oof_tip_prob >= 0.5).astype(int)))

    # Final production models fit on full sample
    final_reg = HistGradientBoostingRegressor(max_iter=120, max_depth=6, random_state=random_state).fit(X, y_fare)
    final_clf = HistGradientBoostingClassifier(max_iter=120, max_depth=5, random_state=random_state).fit(X, y_high_tip)

    # Permutation importance for fare model (subset for speed)
    perm = permutation_importance(final_reg, X[:4000], y_fare[:4000], n_repeats=5, random_state=random_state)
    feat_imp = [
        {"feature": f, "importance_mean": round(float(imp), 4)}
        for f, imp in sorted(zip(FEATURE_COLS, perm.importances_mean), key=lambda x: x[1], reverse=True)
    ]

    # Unsupervised Anomaly Scoring (IsolationForest)
    iso_cols = ["trip_distance", "trip_duration_min", "fare_amount", "tip_amount"]
    iso = IsolationForest(contamination=0.02, random_state=random_state)
    iso_pred = iso.fit_predict(df[iso_cols].to_numpy(dtype=float))
    anomaly_rate_pct = round(float(np.mean(iso_pred == -1) * 100.0), 2)

    bundle = {
        "fare_regressor": final_reg,
        "tip_classifier": final_clf,
        "feature_cols": FEATURE_COLS,
        "conformal_q90_usd": round(conformal_q90, 2),
    }
    joblib.dump(bundle, MODELS_DIR / "uber_dsa_models.joblib")

    report = {
        "sample_rows": int(len(df)),
        "cv_scheme": f"GroupKFold({n_splits}, groups=datetime_id)",
        "fare_prediction": {
            "model": "HistGradientBoostingRegressor + Split-Conformal 90%",
            "oof_r2": round(fare_r2, 4),
            "oof_mae_usd": round(fare_mae, 2),
            "conformal_q90_halfwidth_usd": round(conformal_q90, 2),
            "empirical_90_coverage_pct": round(cov_90 * 100.0, 2),
        },
        "high_tip_propensity": {
            "target": "tip_pct >= 15%",
            "positive_rate_pct": round(float(y_high_tip.mean() * 100.0), 2),
            "oof_roc_auc": round(tip_auc, 4),
            "oof_f1": round(tip_f1, 4),
        },
        "anomaly_detection": {
            "model": "IsolationForest(contamination=0.02)",
            "flagged_anomalies_pct": anomaly_rate_pct,
        },
        "top_features": feat_imp[:6],
    }

    with open(REPORTS_DIR / "ds_modeling_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = train_dsa_models()
    print(json.dumps(rep, indent=2))
