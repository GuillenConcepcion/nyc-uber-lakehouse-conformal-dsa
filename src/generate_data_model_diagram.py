"""
Genera el Diagrama Visual del Data Model Corregido (Star Schema Normalizado + Cuarentena)
en `reports/figures/uber_star_schema_data_model.png`.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "reports" / "figures" / "uber_star_schema_data_model.png"


def draw_table_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    columns: list[str],
    header_color: str = "#0f766e",
    border_color: str = "#14b8a6",
) -> tuple[float, float]:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="#111a2e",
        edgecolor=border_color,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(box)

    header_h = 0.052
    hdr = FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=header_color,
        edgecolor=border_color,
        linewidth=1.2,
        zorder=3,
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - header_h / 2 + 0.008, title, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + h - header_h / 2 - 0.013, subtitle, ha="center", va="center", color="#cbd5e1", fontsize=7.5, zorder=4)

    body_text = "\n".join(columns)
    ax.text(
        x + 0.012,
        y + h - header_h - 0.016,
        body_text,
        ha="left",
        va="top",
        color="#e2e8f0",
        fontsize=7.3,
        family="monospace",
        linespacing=1.35,
        zorder=4,
    )
    return (x + w / 2, y + h / 2)


def generate_data_model_diagram() -> Path:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 10), dpi=170)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.965,
        "Uber TLC Lakehouse — Data Model Corregido (Star Schema Normalizado + Cuarentena)",
        ha="center", va="center", color="#f8fafc", fontsize=14, fontweight="bold",
    )
    ax.text(
        0.5, 0.935,
        "Eliminada trip_distance_dim degenerada • datetime_dim horaria (15 filas) • GPS cuantizado 4 dec • trip_id PK + validate='many_to_one'",
        ha="center", va="center", color="#94a3b8", fontsize=9.5,
    )

    # Center: fact_table
    fc = draw_table_box(
        ax, 0.34, 0.25, 0.32, 0.56,
        "fact_table",
        "98,514 filas limpias (98.51%)",
        [
            "PK  trip_id (int64)",
            "FK  datetime_id -> datetime_dim",
            "FK  passenger_count_id -> passenger_count_dim",
            "FK  rate_code_id -> rate_code_dim",
            "FK  pickup_location_id -> pickup_location_dim",
            "FK  dropoff_location_id -> dropoff_location_dim",
            "FK  payment_type_id -> payment_type_dim",
            "---",
            "    VendorID, store_and_fwd_flag",
            "    tpep_pickup_datetime, tpep_dropoff_datetime",
            "    trip_distance (metrica directa)",
            "    fare_amount, extra, mta_tax, tip_amount",
            "    tolls_amount, improvement_surcharge, total_amount",
            "KPI trip_duration_min, tip_pct, revenue_per_mile",
        ],
        header_color="#1d4ed8",
        border_color="#38bdf8",
    )

    # Left Dimensions
    c_dt = draw_table_box(
        ax, 0.03, 0.67, 0.24, 0.22,
        "datetime_dim",
        "15 filas (granularidad horaria)",
        [
            "PK datetime_id",
            "   pickup_hour_ts",
            "   pick_hour, pick_day",
            "   pick_month, pick_year",
            "   pick_weekday, is_weekend",
        ],
    )
    c_pax = draw_table_box(
        ax, 0.03, 0.42, 0.24, 0.16,
        "passenger_count_dim",
        "6 filas",
        [
            "PK passenger_count_id",
            "   passenger_count",
        ],
    )
    c_rate = draw_table_box(
        ax, 0.03, 0.17, 0.24, 0.18,
        "rate_code_dim",
        "6 filas",
        [
            "PK rate_code_id",
            "   RatecodeID",
            "   rate_code_name",
        ],
    )

    # Right Dimensions
    c_pick = draw_table_box(
        ax, 0.73, 0.67, 0.24, 0.20,
        "pickup_location_dim",
        "57,259 filas (4-dec ~11m, NYC BBox)",
        [
            "PK pickup_location_id",
            "   pickup_latitude",
            "   pickup_longitude",
        ],
    )
    c_drop = draw_table_box(
        ax, 0.73, 0.41, 0.24, 0.20,
        "dropoff_location_dim",
        "67,209 filas (4-dec ~11m, NYC BBox)",
        [
            "PK dropoff_location_id",
            "   dropoff_latitude",
            "   dropoff_longitude",
        ],
    )
    c_pay = draw_table_box(
        ax, 0.73, 0.17, 0.24, 0.18,
        "payment_type_dim",
        "4 filas",
        [
            "PK payment_type_id",
            "   payment_type",
            "   payment_type_name",
        ],
    )

    # Bottom: quarantine_trips
    draw_table_box(
        ax, 0.34, 0.03, 0.32, 0.14,
        "quarantine_trips (Data Lineage)",
        "1,486 filas aisladas (1.49%)",
        [
            "    NULL_ISLAND_COORDS (801) | ZERO_OR_NEG_DISTANCE (538)",
            "    NON_POSITIVE_FARE (101)  | OUT_OF_NYC_BBOX (43) | PAX (3)",
        ],
        header_color="#b45309",
        border_color="#f59e0b",
    )

    # Connector lines (N:1 Star Schema)
    for cx, cy in [c_dt, c_pax, c_rate, c_pick, c_drop, c_pay]:
        ax.plot([cx, fc[0]], [cy, fc[1]], color="#38bdf8", linewidth=1.4, alpha=0.65, zorder=1)

    ax.plot([0.50, 0.50], [0.17, 0.25], color="#f59e0b", linestyle="--", linewidth=1.6, zorder=1)

    fig.savefig(OUT_PATH, bbox_inches="tight")
    plt.close(fig)
    return OUT_PATH


if __name__ == "__main__":
    p = generate_data_model_diagram()
    print(f"[Data Model] Saved: {p}")
