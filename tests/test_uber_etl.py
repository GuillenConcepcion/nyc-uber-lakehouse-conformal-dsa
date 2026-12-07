import sqlite3
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard import DASHBOARD_HTML, generate_uber_dashboard
from src.etl_pipeline import WAREHOUSE_DIR, _load_mage_module, run_local_etl


def test_local_etl_star_schema_and_quarantine_lineage() -> None:
    rep = run_local_etl(export_parquet=True)
    dq = rep["data_quality"]
    assert dq["raw_rows"] == 100000
    assert dq["quarantined_rows"] > 0
    assert dq["clean_rows"] + dq["quarantined_rows"] == dq["raw_rows"]

    fact = pd.read_parquet(WAREHOUSE_DIR / "fact_table.parquet")
    dt_dim = pd.read_parquet(WAREHOUSE_DIR / "datetime_dim.parquet")
    quarantine = pd.read_parquet(WAREHOUSE_DIR / "quarantine_trips.parquet")

    assert len(fact) == dq["clean_rows"]
    assert fact["trip_id"].is_unique
    assert (fact["fare_amount"] > 0).all()
    assert (fact["trip_duration_min"] >= 0).all()
    # Normalized hourly datetime_dim must be drastically smaller than fact_table
    assert len(dt_dim) < len(fact) * 0.05
    # Quarantine persistence with explicit rejection_reason
    assert len(quarantine) == dq["quarantined_rows"]
    assert (quarantine["rejection_reason"].str.len() > 0).all()


def test_mage_extract_and_sqlite_star_schema_contract() -> None:
    extract_mod = _load_mage_module("mage-files/extract.py", "uber_extract")
    raw_df = extract_mod.load_data_from_api()
    extract_mod.test_output(raw_df)

    # Validate Star Schema SQL joins in an in-memory SQLite database
    conn = sqlite3.connect(":memory:")
    for tbl in [
        "fact_table", "datetime_dim", "passenger_count_dim",
        "rate_code_dim", "pickup_location_dim", "dropoff_location_dim", "payment_type_dim",
    ]:
        pd.read_parquet(WAREHOUSE_DIR / f"{tbl}.parquet").head(500).to_sql(tbl, conn, index=False)

    sql_res = pd.read_sql_query(
        """
        SELECT f.trip_id, d.pick_hour, p.passenger_count, f.trip_distance,
               r.rate_code_name, pay.payment_type_name, f.total_amount
        FROM fact_table f
        JOIN datetime_dim d ON f.datetime_id = d.datetime_id
        JOIN passenger_count_dim p ON f.passenger_count_id = p.passenger_count_id
        JOIN rate_code_dim r ON f.rate_code_id = r.rate_code_id
        JOIN pickup_location_dim pick ON f.pickup_location_id = pick.pickup_location_id
        JOIN dropoff_location_dim drop_dim ON f.dropoff_location_id = drop_dim.dropoff_location_id
        JOIN payment_type_dim pay ON f.payment_type_id = pay.payment_type_id
        """,
        conn,
    )
    assert len(sql_res) == 500
    conn.close()


def test_analytics_mart_and_html_dashboard() -> None:
    mart = pd.read_parquet(WAREHOUSE_DIR / "tbl_analytics.parquet")
    assert {"trip_id", "payment_type_name", "rate_code_name", "tip_pct", "revenue_per_mile"}.issubset(mart.columns)

    html_path = generate_uber_dashboard(DASHBOARD_HTML)
    assert html_path.exists()
    assert "Uber TLC Star-Schema Lakehouse" in html_path.read_text(encoding="utf-8")


def test_dsa_modeling_conformal_and_fastapi_endpoints() -> None:
    from fastapi.testclient import TestClient
    from src.api import app
    from src.ds_modeling import train_dsa_models

    ds_rep = train_dsa_models(sample_n=8000)
    assert ds_rep["fare_prediction"]["oof_r2"] > 0.80
    assert ds_rep["fare_prediction"]["empirical_90_coverage_pct"] >= 85.0
    assert ds_rep["high_tip_propensity"]["oof_roc_auc"] > 0.70

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/monitoring/drift").status_code == 200

    pred = client.post(
        "/dispatch/recommend",
        json={"pick_hour": 18, "trip_distance_mi": 4.5, "trip_duration_min": 20.0},
    )
    assert pred.status_code == 200
    body = pred.json()
    assert body["fare_p05_usd"] <= body["predicted_total_usd"] <= body["fare_p95_usd"]
    assert body["dispatch_action"] in {"AIRPORT_PREMIUM_QUEUE", "HIGH_YIELD_SURGE_ZONE", "STANDARD_CRUISE"}


def test_statistical_analysis_and_significant_variables_artifact() -> None:
    from src.statistical_analysis import run_statistical_analysis

    rep = run_statistical_analysis(export_figure=True)
    assert Path(rep["artifact_figure_path"]).exists()
    inf = rep["inferential_tests"]
    assert inf["chi2_payment_type_vs_high_tip"]["cramers_v"] > 0.50
    assert inf["kruskal_wallis_hourly_rev_per_mile"]["significant_alpha_05"] is True
    assert rep["significant_variables_ranking"][0]["abs_spearman_total"] > 0.90


def test_casuistic_and_mathematical_models() -> None:
    from src.casuistic_analysis import run_casuistic_analysis

    rep = run_casuistic_analysis(export_figure=True)
    assert Path(rep["figure_path"]).exists()
    assert len(rep["casuistic_cohorts"]) == 6
    ols = rep["mathematical_model_1_ols_hc3"]
    assert ols["r2"] > 0.85
    assert all((c["vif"] is None or c["vif"] < 5.0) for c in ols["coefficients"])
    logit = rep["mathematical_model_2_logit_high_tip"]
    assert logit["converged"] is True
    assert logit["mcfadden_pseudo_r2"] > 0.40
