"""
Análisis Casuístico y Modelado Matemático–Estadístico (`src/casuistic_analysis.py`)
para el Lakehouse Uber TLC (`N = 98,514` viajes limpios + `1,486` en cuarentena).

Incluye:
1. Casuística Operativa (6 cohortes reales: Viajes Cortos Alto Yield, Aeroportuarios,
   Tarjeta vs. Efectivo, Hora Pico vs. Valle, Anomalías de Taxímetro y Cuarentena).
2. Modelo Matemático 1 — Regresión Lineal Estructural con Errores Robustos HC3 y VIF:
   Total = b0 + b1*Distance + b2*Duration + b3*CreditCard + b4*Airport + b5*PeakHour.
3. Modelo Matemático 2 — Modelo Logístico (MLE Logit) para Propensión de Alta Propina
   (tip_pct >= 15%) con Odds Ratios e IC 95%.
4. Modelo 3 — Curva Velocidad Implícita (mph) vs. Yield ($/mi) por franja horaria.
5. Artefacto Visual (`reports/figures/uber_casuistic_mathematical_model.png`).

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
from scipy import optimize, stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

WAREHOUSE_DIR = PROJECT_ROOT / "data" / "warehouse"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

plt.style.use("seaborn-v0_8-whitegrid")


def _fit_ols_hc3(X: np.ndarray, y: np.ndarray, names: List[str]) -> Dict[str, Any]:
    """Fit OLS with White/MacKinnon-White HC3 heteroskedasticity-robust SEs and VIF."""
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat

    # Hat matrix diagonal h_ii = x_i^T (X^T X)^-1 x_i
    h_diag = np.sum((X @ XtX_inv) * X, axis=1)
    h_diag = np.clip(h_diag, 0.0, 0.99)
    scale = (resid / (1.0 - h_diag)) ** 2
    meat = (X * scale[:, None]).T @ X
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se_hc3 = np.sqrt(np.maximum(1e-12, np.diag(cov_hc3)))

    t_stats = beta / se_hc3
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=max(1, n - p)))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    adj_r2 = 1.0 - (1.0 - r2) * ((n - 1) / max(1, n - p))
    rmse = float(np.sqrt(ss_res / max(1, n)))

    # VIF for non-intercept features
    vifs: Dict[str, float] = {}
    X_no_int = X[:, 1:]
    for j in range(X_no_int.shape[1]):
        yj = X_no_int[:, j]
        Xj = np.column_stack([np.ones(n), np.delete(X_no_int, j, axis=1)])
        bj = np.linalg.pinv(Xj.T @ Xj) @ (Xj.T @ yj)
        r2_j = 1.0 - np.sum((yj - Xj @ bj) ** 2) / max(1e-12, np.sum((yj - np.mean(yj)) ** 2))
        vifs[names[j + 1]] = round(float(1.0 / max(1e-6, 1.0 - r2_j)), 3)

    coeffs = []
    for name, b, se, ts, pv in zip(names, beta, se_hc3, t_stats, p_vals):
        coeffs.append(
            {
                "term": name,
                "estimate": round(float(b), 4),
                "se_hc3": round(float(se), 4),
                "t_stat": round(float(ts), 2),
                "p_value": float(f"{pv:.3e}"),
                "vif": vifs.get(name),
            }
        )

    return {
        "n_obs": int(n),
        "r2": round(float(r2), 4),
        "adj_r2": round(float(adj_r2), 4),
        "rmse_usd": round(rmse, 3),
        "coefficients": coeffs,
    }


def _fit_logit_mle(X: np.ndarray, y: np.ndarray, names: List[str]) -> Dict[str, Any]:
    """Fit Logistic Regression via MLE (L-BFGS-B) with Hessian SEs and Odds Ratios."""
    n, p = X.shape

    def nll(w: np.ndarray) -> float:
        logits = np.clip(X @ w, -20.0, 20.0)
        return float(np.sum(np.logaddexp(0.0, logits) - y * logits) + 1e-4 * np.sum(w[1:] ** 2))

    res = optimize.minimize(nll, np.zeros(p), method="L-BFGS-B", options={"maxiter": 400})
    w_hat = res.x
    logits = np.clip(X @ w_hat, -20.0, 20.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    weights = np.maximum(1e-6, probs * (1.0 - probs))
    fisher = (X * weights[:, None]).T @ X + 1e-4 * np.eye(p)
    cov = np.linalg.pinv(fisher)
    se = np.sqrt(np.maximum(1e-12, np.diag(cov)))

    # McFadden Pseudo-R2
    p_bar = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    ll_null = float(np.sum(y * np.log(p_bar) + (1.0 - y) * np.log(1.0 - p_bar)))
    ll_full = float(-np.sum(np.logaddexp(0.0, logits) - y * logits))
    pseudo_r2 = 1.0 - (ll_full / ll_null)

    terms = []
    for name, b, s in zip(names, w_hat, se):
        z = b / s
        pv = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
        or_val = float(np.exp(np.clip(b, -10.0, 10.0)))
        or_lo = float(np.exp(np.clip(b - 1.96 * s, -10.0, 10.0)))
        or_hi = float(np.exp(np.clip(b + 1.96 * s, -10.0, 10.0)))
        terms.append(
            {
                "term": name,
                "log_odds": round(float(b), 4),
                "se": round(float(s), 4),
                "odds_ratio": round(or_val, 4),
                "or_ci95": [round(or_lo, 4), round(or_hi, 4)],
                "p_value": float(f"{pv:.3e}"),
            }
        )

    return {
        "n_obs": int(n),
        "mcfadden_pseudo_r2": round(float(pseudo_r2), 4),
        "converged": bool(res.success),
        "terms": terms,
    }


def run_casuistic_analysis(export_figure: bool = True) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    mart = pd.read_parquet(WAREHOUSE_DIR / "tbl_analytics.parquet")
    quarantine = pd.read_parquet(WAREHOUSE_DIR / "quarantine_trips.parquet")

    mart["is_credit_card"] = (mart["payment_type_name"] == "Credit card").astype(float)
    mart["is_airport"] = mart["rate_code_name"].isin(["JFK", "Newark"]).astype(float)
    mart["is_peak_hour"] = mart["pick_hour"].isin([7, 8, 9, 17, 18, 19]).astype(float)
    mart["high_tip"] = (mart["tip_pct"] >= 15.0).astype(float)
    mart["implied_speed_mph"] = np.where(
        mart["trip_duration_min"] > 0.5,
        mart["trip_distance"] / (mart["trip_duration_min"] / 60.0),
        np.nan,
    )

    # 1. Casuística Operativa (6 Escenarios Reales)
    def _case_metrics(sub: pd.DataFrame, label: str) -> Dict[str, Any]:
        q25, med, q75 = np.percentile(sub["total_amount"], [25, 50, 75])
        return {
            "case": label,
            "trips": int(len(sub)),
            "share_pct": round(float(len(sub) / len(mart) * 100.0), 2),
            "total_revenue_usd": round(float(sub["total_amount"].sum()), 2),
            "median_total_usd": round(float(med), 2),
            "iqr_total_usd": round(float(q75 - q25), 2),
            "median_rev_per_mile": round(float(sub["revenue_per_mile"].median()), 2),
            "high_tip_rate_pct": round(float(sub["high_tip"].mean() * 100.0), 2),
        }

    cases = [
        _case_metrics(mart[mart["trip_distance"] <= 1.5], "Caso 1: Micro-viajes Urbanos (<= 1.5 mi)"),
        _case_metrics(mart[mart["is_airport"] == 1.0], "Caso 2: Rutas Aeroportuarias (JFK / Newark)"),
        _case_metrics(mart[mart["payment_type_name"] == "Credit card"], "Caso 3: Pago Electrónico (Credit Card)"),
        _case_metrics(mart[mart["payment_type_name"] == "Cash"], "Caso 4: Pago en Efectivo (Cash)"),
        _case_metrics(mart[mart["is_peak_hour"] == 1.0], "Caso 5: Congestión Hora Pico (7-9h, 17-19h)"),
        _case_metrics(mart[mart["revenue_per_mile"] > 20.0], "Caso 6: Yield Extremo (> $20/milla)"),
    ]

    # 2. Modelo Matemático 1: OLS-HC3 Estructural de Tarifa Total
    feat_names = ["intercept", "trip_distance", "trip_duration_min", "is_credit_card", "is_airport", "is_peak_hour"]
    X_ols = np.column_stack(
        [
            np.ones(len(mart)),
            mart["trip_distance"].to_numpy(dtype=float),
            mart["trip_duration_min"].to_numpy(dtype=float),
            mart["is_credit_card"].to_numpy(dtype=float),
            mart["is_airport"].to_numpy(dtype=float),
            mart["is_peak_hour"].to_numpy(dtype=float),
        ]
    )
    y_ols = mart["total_amount"].to_numpy(dtype=float)
    ols_model = _fit_ols_hc3(X_ols, y_ols, feat_names)

    # 3. Modelo Matemático 2: Logit MLE para Propensión de Alta Propina (tip_pct >= 15%)
    logit_names = ["intercept", "trip_distance", "trip_duration_min", "is_credit_card", "is_peak_hour"]
    X_logit = np.column_stack(
        [
            np.ones(len(mart)),
            mart["trip_distance"].to_numpy(dtype=float),
            mart["trip_duration_min"].to_numpy(dtype=float),
            mart["is_credit_card"].to_numpy(dtype=float),
            mart["is_peak_hour"].to_numpy(dtype=float),
        ]
    )
    y_logit = mart["high_tip"].to_numpy(dtype=float)
    logit_model = _fit_logit_mle(X_logit, y_logit, logit_names)

    # 4. Dinámica Horaria: Velocidad Implícita vs Yield ($/mi)
    hourly_kinematics = (
        mart.dropna(subset=["implied_speed_mph"])
        .groupby("pick_hour")
        .agg(
            trips=("trip_id", "count"),
            median_speed_mph=("implied_speed_mph", "median"),
            median_rev_per_mile=("revenue_per_mile", "median"),
            median_total_usd=("total_amount", "median"),
        )
        .reset_index()
        .round(2)
        .to_dict("records")
    )

    fig_path = FIGURES_DIR / "uber_casuistic_mathematical_model.png"
    if export_figure:
        _plot_casuistic_models(cases, ols_model, logit_model, hourly_kinematics, fig_path)

    report = {
        "quarantine_summary": {
            "total_quarantined": int(len(quarantine)),
            "breakdown": {str(k): int(v) for k, v in quarantine["rejection_reason"].value_counts().items()},
        },
        "casuistic_cohorts": cases,
        "mathematical_model_1_ols_hc3": ols_model,
        "mathematical_model_2_logit_high_tip": logit_model,
        "hourly_kinematics": hourly_kinematics,
        "figure_path": str(fig_path),
    }

    with open(REPORTS_DIR / "casuistic_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def _plot_casuistic_models(
    cases: List[Dict[str, Any]],
    ols: Dict[str, Any],
    logit: Dict[str, Any],
    hourly: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)

    # Panel A: Casuística — Yield Mediano ($/milla) vs Mediana Tarifa Total
    ax1 = axes[0, 0]
    labels = [c["case"].split(":")[0] + "\n" + c["case"].split(":")[1].strip()[:22] for c in cases]
    rpms = [c["median_rev_per_mile"] for c in cases]
    bars1 = ax1.barh(labels[::-1], rpms[::-1], color="#0ea5e9", edgecolor="#0f172a")
    ax1.set_title("A. Casuística Operativa: Yield Mediano ($/Milla) por Cohorte", fontweight="bold")
    ax1.set_xlabel("Mediana Ingreso / Milla (USD/mi)")
    ax1.set_xlim(0, max(rpms) * 1.22)
    for b, v in zip(bars1, rpms[::-1]):
        ax1.text(v + 0.5, b.get_y() + b.get_height() / 2, f"${v:.2f}/mi", va="center", fontsize=8.5, fontweight="bold")

    # Panel B: Modelo Estructural OLS-HC3 (Efecto Marginal en USD)
    ax2 = axes[0, 1]
    terms = [c for c in ols["coefficients"] if c["term"] != "intercept"]
    t_names = [t["term"] for t in terms][::-1]
    t_est = [t["estimate"] for t in terms][::-1]
    t_err = [1.96 * t["se_hc3"] for t in terms][::-1]
    ax2.barh(t_names, t_est, xerr=t_err, color="#14b8a6", edgecolor="#0f172a", capsize=4)
    ax2.axvline(0.0, color="#64748b", linewidth=1.0)
    ax2.set_title(f"B. Modelo OLS-HC3 (R²={ols['r2']:.4f}, RMSE=${ols['rmse_usd']})", fontweight="bold")
    ax2.set_xlabel("Impacto Marginal en Tarifa Total (USD) ± IC 95%")

    # Panel C: Modelo Logit MLE — Odds Ratios (Propensión Propina >= 15%)
    ax3 = axes[1, 0]
    l_terms = [t for t in logit["terms"] if t["term"] != "intercept"]
    l_names = [t["term"] for t in l_terms][::-1]
    l_or = [t["odds_ratio"] for t in l_terms][::-1]
    ax3.barh(l_names, l_or, color="#8b5cf6", edgecolor="#0f172a")
    ax3.axvline(1.0, color="#ef4444", linestyle="--", linewidth=1.3, label="OR = 1.0 (Neutro)")
    ax3.set_xscale("log")
    ax3.set_title(f"C. Modelo Logit Propina ≥15% (Pseudo-R²={logit['mcfadden_pseudo_r2']:.4f})", fontweight="bold")
    ax3.set_xlabel("Odds Ratio (Escala Log)")
    ax3.legend(loc="lower right", fontsize=8.5)
    for idx, val in enumerate(l_or):
        ax3.text(val * 1.08, idx, f"OR={val:.2f}", va="center", fontsize=8.5, fontweight="bold")

    # Panel D: Cinemática Horaria (Velocidad Implícita mph vs Yield $/mi)
    ax4 = axes[1, 1]
    hrs = [h["pick_hour"] for h in hourly]
    spd = [h["median_speed_mph"] for h in hourly]
    yld = [h["median_rev_per_mile"] for h in hourly]
    ax4.plot(hrs, yld, marker="o", color="#f59e0b", linewidth=2.2, label="Yield Mediano ($/mi)")
    ax4.set_xlabel("Hora de Recogida (0–23h)")
    ax4.set_ylabel("Yield ($/mi)", color="#f59e0b", fontweight="bold")
    ax4_r = ax4.twinx()
    ax4_r.plot(hrs, spd, marker="s", linestyle="--", color="#3b82f6", linewidth=2.0, label="Velocidad (mph)")
    ax4_r.set_ylabel("Velocidad Implícita (mph)", color="#3b82f6", fontweight="bold")
    ax4.set_title("D. Dinámica Congestión: Velocidad (mph) vs. Yield ($/mi)", fontweight="bold")

    fig.suptitle(
        "Uber TLC Lakehouse — Análisis Casuístico & Modelos Matemáticos (OLS-HC3 + Logit MLE)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    rep = run_casuistic_analysis(export_figure=True)
    print("OLS-HC3:", json.dumps(rep["mathematical_model_1_ols_hc3"], indent=2))
    print("Logit MLE:", json.dumps(rep["mathematical_model_2_logit_high_tip"], indent=2))
    print("Cases:", json.dumps(rep["casuistic_cohorts"], indent=2))
