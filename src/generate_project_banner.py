"""
Genera el banner de portada de alta resolución (16:9) del proyecto en
`images/nyc_mobility_lakehouse_banner.png`.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_ROOT / "images"
BANNER_PATH = IMAGES_DIR / "nyc_mobility_lakehouse_banner.png"
LOGO_SRC = PROJECT_ROOT.parent / "telco-causal-pricing-odysseus" / "images" / "guillen_logo.png"


def generate_banner() -> Path:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if LOGO_SRC.exists() and not (IMAGES_DIR / "guillen_logo.png").exists():
        shutil.copy2(LOGO_SRC, IMAGES_DIR / "guillen_logo.png")

    fig, ax = plt.subplots(figsize=(16, 6.2), dpi=180)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Subtle background grid on right half (NYC mobility grid)
    for gx in np.linspace(9.4, 15.6, 13):
        ax.plot([gx, gx], [0.5, 5.7], color="#1e293b", linewidth=0.8, alpha=0.65, zorder=1)
    for gy in np.linspace(0.6, 5.6, 11):
        ax.plot([9.2, 15.7], [gy, gy], color="#1e293b", linewidth=0.8, alpha=0.65, zorder=1)

    # Conformal 90% Prediction Band + trajectory curve on right
    x = np.linspace(9.5, 15.4, 120)
    y_true = 2.6 + 1.15 * np.sin((x - 9.5) * 0.75) + 0.25 * (x - 9.5)
    band = 0.42 + 0.06 * np.sin((x - 9.5) * 1.4)
    ax.fill_between(x, y_true - band, y_true + band, color="#14b8a6", alpha=0.18, zorder=2)
    ax.plot(x, y_true + band, color="#38bdf8", linestyle="--", linewidth=1.1, alpha=0.7, zorder=3)
    ax.plot(x, y_true - band, color="#38bdf8", linestyle="--", linewidth=1.1, alpha=0.7, zorder=3)
    ax.plot(x, y_true, color="#14b8a6", linewidth=3.0, zorder=4)

    # Glowing Star-Schema / Mobility nodes
    nodes_x = [10.0, 11.4, 12.6, 13.9, 15.0]
    nodes_y = [2.75, 4.15, 3.35, 3.85, 4.95]
    ax.scatter(nodes_x, nodes_y, s=160, color="#f59e0b", edgecolors="#0b1220", linewidth=2.0, zorder=5)
    ax.scatter(nodes_x, nodes_y, s=420, color="#f59e0b", alpha=0.18, zorder=4)

    # Left typography & KPI pills
    ax.text(
        0.75, 4.95,
        "ODYSSEUS LAKEHOUSE & DECISION SCIENCE",
        color="#14b8a6", fontsize=11.5, fontweight="bold", family="sans-serif",
    )
    ax.text(
        0.75, 4.05,
        "NYC MOBILITY LAKEHOUSE &\nCONFORMAL PRICING ENGINE",
        color="#f8fafc", fontsize=25, fontweight="bold", family="sans-serif", va="center", linespacing=1.22,
    )
    ax.text(
        0.75, 2.75,
        "Star Schema Parquet · OLS-HC3 & Logit MLE · Split-Conformal 90% ML · FastAPI",
        color="#94a3b8", fontsize=11.5, family="sans-serif",
    )

    pills = [
        ("98,514 Clean Trips (98.51%)", "#0f766e", "#5eead4", 0.75, 3.25),
        ("Fare OOF R² = 0.9621", "#1d4ed8", "#93c5fd", 4.25, 2.60),
        ("90% Conformal Coverage", "#6d28d9", "#ddd6fe", 7.10, 2.75),
    ]
    for label, bg, fg, px, pw in pills:
        pill = FancyBboxPatch(
            (px, 1.35), pw, 0.56,
            boxstyle="round,pad=0.05,rounding_size=0.25",
            facecolor=bg, edgecolor=fg, linewidth=1.2, alpha=0.88, zorder=5,
        )
        ax.add_patch(pill)
        ax.text(px + pw / 2, 1.63, label, ha="center", va="center", color="#ffffff", fontsize=10, fontweight="bold", zorder=6)

    ax.text(
        0.75, 0.65,
        "Lead Architect: Guillén Concepción  •  Senior Data Scientist & MLOps Engineer",
        color="#64748b", fontsize=9.8, family="sans-serif",
    )

    fig.savefig(BANNER_PATH, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return BANNER_PATH


if __name__ == "__main__":
    p = generate_banner()
    print(f"[Banner] Saved: {p}")
