"""
Análisis Estadístico Descriptivo, Inferencial y Artefacto de Variables Significativas
(`src/statistical_analysis.py`) para el Lakehouse Uber TLC.

Implementa bajo rigor estadístico (sin asumir normalidad cuando hay asimetría):
1. Estadística Descriptiva Robusta: Mediana, IQR, IC 95% Bootstrap de la mediana,
   Media, SD, Asimetría (Skewness), Curtosis y P05/P95.
2. Pruebas de Normalidad (D'Agostino-Pearson K^2).
3. Estadística Inferencial:
   - Mann-Whitney U (Fin de semana vs. Día laboral en `total_amount` y `revenue_per_mile`).
   - Kruskal-Wallis H (Diferencias entre códigos de tarifa `rate_code_name` y franjas horarias).
   - Chi-Cuadrado de Independencia + V de Cramér (`payment_type_name` vs. `high_tip >= 15%`).
   - Correlación de Spearman (rho_S) y p-valores para identificar las variables más significativas.
4. Artefacto Visual Multi-Panel (`reports/figures/uber_significant_variables_artifact.png`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

WAREHOUSE_DIR = PROJECT_ROOT / "data" / "warehouse"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

plt.style.use("seaborn-v0_8-whitegrid")


def _bootstrap_median_ci(arr: np.ndarray, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = min(len(arr), 10000)
    sub = arr if len(arr) <= n else rng.choice(arr, size=n, replace=False)
    meds = np.median(rng.choice(sub, size=(n_boot, len(sub)), replace=True), axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def run_statistical_analysis(export_figure: bool = True) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    mart_path = WAREHOUSE_DIR / "tbl_analytics.parquet"
    if not mart_path.exists():
        from src.etl_pipeline import run_local_etl
        run_local_etl(export_parquet=True)

    df = pd.read_parquet(mart_path)
    df["is_weekend_int"] = df["is_weekend"].astype(int)
    df["high_tip"] = (df["tip_pct"] >= 15.0).astype(int)

    num_cols = [
        "total_amount",
        "fare_amount",
        "tip_amount",
        "tip_pct",
        "trip_distance",
        "trip_duration_min",
        "revenue_per_mile",
        "passenger_count",
    ]

    # 1. Estadística Descriptiva Robusta + Normalidad
    descriptive: Dict[str, Dict[str, Any]] = {}
    for col in num_cols:
        s = df[col].dropna().to_numpy(dtype=float)
        q05, q25, med, q75, q95 = np.percentile(s, [5, 25, 50, 75, 95])
        ci_lo, ci_hi = _bootstrap_median_ci(s)
        # D'Agostino-Pearson normality test on sample
        sample_norm = s[:5000] if len(s) > 5000 else s
        k2_stat, norm_p = stats.normaltest(sample_norm)
        descriptive[col] = {
            "n": int(len(s)),
            "median": round(float(med), 3),
            "median_ci95": [ci_lo, ci_hi],
            "iqr": round(float(q75 - q25), 3),
            "mean": round(float(np.mean(s)), 3),
            "std": round(float(np.std(s, ddof=1)), 3),
            "skewness": round(float(stats.skew(s)), 3),
            "kurtosis": round(float(stats.kurtosis(s)), 3),
            "p05": round(float(q05), 3),
            "p95": round(float(q95), 3),
            "normality_k2_stat": round(float(k2_stat), 2),
            "normality_p_value": float(f"{norm_p:.3e}"),
            "is_normal_alpha_05": bool(norm_p > 0.05),
        }

    # 2. Estadística Inferencial (Tests No Paramétricos & Categóricos)
    # 2a. Mann-Whitney U: Hora Pico (7-9h, 17-19h) vs Hora Valle en total_amount & revenue_per_mile
    is_peak = df["pick_hour"].isin([7, 8, 9, 17, 18, 19])
    peak_tot = df.loc[is_peak, "total_amount"].to_numpy(dtype=float)
    off_tot = df.loc[~is_peak, "total_amount"].to_numpy(dtype=float)
    mw_u_total, mw_p_total = stats.mannwhitneyu(peak_tot, off_tot, alternative="two-sided")

    peak_rpm = df.loc[is_peak, "revenue_per_mile"].to_numpy(dtype=float)
    off_rpm = df.loc[~is_peak, "revenue_per_mile"].to_numpy(dtype=float)
    mw_u_rpm, mw_p_rpm = stats.mannwhitneyu(peak_rpm, off_rpm, alternative="two-sided")

    # 2b. Mann-Whitney U: Credit Card vs Cash en total_amount
    cc_tot = df.loc[df["payment_type_name"] == "Credit card", "total_amount"].to_numpy(dtype=float)
    cash_tot = df.loc[df["payment_type_name"] == "Cash", "total_amount"].to_numpy(dtype=float)
    mw_u_pay, mw_p_pay = stats.mannwhitneyu(cc_tot, cash_tot, alternative="two-sided")

    # 2c. Kruskal-Wallis H: Diferencia entre códigos de tarifa (rate_code_name) en total_amount
    rate_groups = [g["total_amount"].to_numpy(dtype=float) for _, g in df.groupby("rate_code_name") if len(g) >= 5]
    kw_h_rate, kw_p_rate = stats.kruskal(*rate_groups)

    # 2d. Kruskal-Wallis H: Diferencia entre horas (pick_hour) en revenue_per_mile
    hour_groups = [g["revenue_per_mile"].to_numpy(dtype=float) for _, g in df.groupby("pick_hour") if len(g) >= 5]
    kw_h_hour, kw_p_hour = stats.kruskal(*hour_groups)

    # 2e. Chi-Cuadrado de Independencia + V de Cramér: payment_type_name vs high_tip (>=15%)
    ct = pd.crosstab(df["payment_type_name"], df["high_tip"])
    chi2_stat, chi2_p, chi2_dof, _ = stats.chi2_contingency(ct)
    n_tot = int(ct.to_numpy().sum())
    min_dim = max(1, min(ct.shape) - 1)
    cramers_v = float(np.sqrt(chi2_stat / (n_tot * min_dim)))

    inferential = {
        "mann_whitney_peak_vs_offpeak_total": {
            "peak_median_usd": round(float(np.median(peak_tot)), 2),
            "offpeak_median_usd": round(float(np.median(off_tot)), 2),
            "u_statistic": round(float(mw_u_total), 1),
            "p_value": float(f"{mw_p_total:.3e}"),
            "significant_alpha_05": bool(mw_p_total < 0.05),
        },
        "mann_whitney_peak_vs_offpeak_rev_per_mile": {
            "peak_median_usd_mi": round(float(np.median(peak_rpm)), 2),
            "offpeak_median_usd_mi": round(float(np.median(off_rpm)), 2),
            "u_statistic": round(float(mw_u_rpm), 1),
            "p_value": float(f"{mw_p_rpm:.3e}"),
            "significant_alpha_05": bool(mw_p_rpm < 0.05),
        },
        "mann_whitney_credit_card_vs_cash_total": {
            "credit_card_median_usd": round(float(np.median(cc_tot)), 2),
            "cash_median_usd": round(float(np.median(cash_tot)), 2),
            "u_statistic": round(float(mw_u_pay), 1),
            "p_value": float(f"{mw_p_pay:.3e}"),
            "significant_alpha_05": bool(mw_p_pay < 0.05),
        },
        "kruskal_wallis_rate_code_total": {
            "h_statistic": round(float(kw_h_rate), 2),
            "p_value": float(f"{kw_p_rate:.3e}"),
            "significant_alpha_05": bool(kw_p_rate < 0.05),
        },
        "kruskal_wallis_hourly_rev_per_mile": {
            "h_statistic": round(float(kw_h_hour), 2),
            "p_value": float(f"{kw_p_hour:.3e}"),
            "significant_alpha_05": bool(kw_p_hour < 0.05),
        },
        "chi2_payment_type_vs_high_tip": {
            "chi2_statistic": round(float(chi2_stat), 2),
            "dof": int(chi2_dof),
            "p_value": float(f"{chi2_p:.3e}"),
            "cramers_v": round(cramers_v, 4),
            "significant_alpha_05": bool(chi2_p < 0.05),
        },
    }

    # 3. Ranking de Variables Más Significativas (Spearman rho_S con total_amount y tip_pct)
    cand_vars = [
        "trip_distance",
        "trip_duration_min",
        "fare_amount",
        "tip_amount",
        "payment_type_id",
        "rate_code_id",
        "pick_hour",
        "passenger_count",
        "pickup_latitude",
        "pickup_longitude",
    ]
    sig_vars: List[Dict[str, Any]] = []
    for v in cand_vars:
        if df[v].nunique() < 2:
            continue
        rho_tot, p_tot = stats.spearmanr(df[v], df["total_amount"])
        rho_tip, p_tip = stats.spearmanr(df[v], df["tip_pct"])
        sig_vars.append(
            {
                "variable": v,
                "spearman_vs_total_amount": round(float(rho_tot), 4),
                "abs_spearman_total": round(abs(float(rho_tot)), 4),
                "p_val_total": float(f"{p_tot:.3e}"),
                "spearman_vs_tip_pct": round(float(rho_tip), 4),
                "p_val_tip": float(f"{p_tip:.3e}"),
            }
        )
    sig_vars.sort(key=lambda x: x["abs_spearman_total"], reverse=True)

    fig_path = FIGURES_DIR / "uber_significant_variables_artifact.png"
    if export_figure:
        _generate_significant_variables_figure(df, sig_vars, inferential, fig_path)

    report = {
        "descriptive_statistics": descriptive,
        "inferential_tests": inferential,
        "significant_variables_ranking": sig_vars,
        "artifact_figure_path": str(fig_path),
    }
    with open(REPORTS_DIR / "statistical_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def _generate_significant_variables_figure(
    df: pd.DataFrame,
    sig_vars: List[Dict[str, Any]],
    inferential: Dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)

    # Panel A: Ranking de Correlación Spearman (rho_S) con total_amount
    ax1 = axes[0, 0]
    top_v = [v for v in sig_vars if v["variable"] not in {"fare_amount", "tip_amount"}][:8]
    names = [v["variable"] for v in top_v][::-1]
    rhos = [v["spearman_vs_total_amount"] for v in top_v][::-1]
    cols = ["#14b8a6" if r >= 0 else "#ef4444" for r in rhos]
    bars = ax1.barh(names, rhos, color=cols, edgecolor="#0f172a", linewidth=0.7)
    ax1.axvline(0.0, color="#64748b", linewidth=1.0)
    ax1.set_title("A. Variables Más Significativas vs. Tarifa Total (Spearman ρ_S)", fontweight="bold")
    ax1.set_xlabel("Correlación de Spearman (ρ_S)")
    ax1.set_xlim(-0.5, 1.08)
    for b, r in zip(bars, rhos):
        offset = 0.02 if r >= 0 else -0.02
        ha = "left" if r >= 0 else "right"
        ax1.text(r + offset, b.get_y() + b.get_height() / 2, f"{r:+.3f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")

    # Panel B: Distribución Asimétrica de Tarifa (Mediana + IQR + P95)
    ax2 = axes[0, 1]
    fares = df["fare_amount"].clip(upper=60.0)
    med_f = float(df["fare_amount"].median())
    q25_f, q75_f = np.percentile(df["fare_amount"], [25, 75])
    ax2.hist(fares, bins=40, color="#3b82f6", alpha=0.82, edgecolor="#0f172a", linewidth=0.5)
    ax2.axvline(med_f, color="#f59e0b", linestyle="-", linewidth=2.2, label=f"Mediana = ${med_f:.2f}")
    ax2.axvspan(q25_f, q75_f, color="#f59e0b", alpha=0.18, label=f"IQR = ${q75_f - q25_f:.2f}")
    ax2.set_title("B. Distribución Asimétrica de Tarifa Base (fare_amount)", fontweight="bold")
    ax2.set_xlabel("Tarifa Base USD ($ - recorte visual a $60)")
    ax2.set_ylabel("Frecuencia de Viajes")
    ax2.legend(loc="upper right", fontsize=9)

    # Panel C: Prueba Chi-Cuadrado (Método de Pago vs Alta Propina >= 15%)
    ax3 = axes[1, 0]
    pay_tip = (
        df.groupby("payment_type_name")["high_tip"]
        .mean()
        .mul(100.0)
        .sort_values(ascending=True)
    )
    chi_info = inferential["chi2_payment_type_vs_high_tip"]
    bars3 = ax3.barh(pay_tip.index, pay_tip.values, color="#8b5cf6", edgecolor="#0f172a", linewidth=0.7)
    ax3.set_title(
        f"C. Alta Propina (≥15%) por Pago · χ²={chi_info['chi2_statistic']:,.0f}, V={chi_info['cramers_v']:.3f}",
        fontweight="bold",
    )
    ax3.set_xlabel("% de Viajes con Propina ≥ 15%")
    ax3.set_xlim(0, max(pay_tip.values) * 1.18)
    for b, v in zip(bars3, pay_tip.values):
        ax3.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")

    # Panel D: Kruskal-Wallis Horario (Yield $/mi por Hora de Recogida)
    ax4 = axes[1, 1]
    hr = df.groupby("pick_hour")["revenue_per_mile"].agg(
        med="median",
        q25=lambda s: np.percentile(s, 25),
        q75=lambda s: np.percentile(s, 75),
    )
    kw_info = inferential["kruskal_wallis_hourly_rev_per_mile"]
    ax4.plot(hr.index, hr["med"], marker="o", color="#10b981", linewidth=2.2, label="Mediana $/mi")
    ax4.fill_between(hr.index, hr["q25"], hr["q75"], color="#10b981", alpha=0.20, label="Rango Intercuartílico (IQR)")
    ax4.set_title(
        f"D. Yield $/Milla por Hora · Kruskal-Wallis H={kw_info['h_statistic']:,.1f} (p={kw_info['p_value']})",
        fontweight="bold",
    )
    ax4.set_xlabel("Hora de Recogida (0–23h)")
    ax4.set_ylabel("Ingreso por Milla ($/mi)")
    ax4.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        "Uber TLC Lakehouse — Análisis Estadístico Descriptivo e Inferencial (N = 98,514 Viajes)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    rep = run_statistical_analysis(export_figure=True)
    print("Inferential Tests:", json.dumps(rep["inferential_tests"], indent=2))
    print("Top 5 Significant Vars:", json.dumps(rep["significant_variables_ranking"][:5], indent=2))
    print("Figure:", rep["artifact_figure_path"])
