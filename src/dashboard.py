"""
Standalone HTML5 Executive Analytics Dashboard (`src/dashboard.py`) for Uber TLC Lakehouse.

Generates `reports/uber_analytics_dashboard.html` with interactive Plotly.js charts
from `reports/analytics_summary.json`.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "reports"
DASHBOARD_HTML = REPORTS_DIR / "uber_analytics_dashboard.html"


def generate_uber_dashboard(output_path: Path = DASHBOARD_HTML) -> Path:
    summary_path = REPORTS_DIR / "analytics_summary.json"
    if not summary_path.exists():
        from src.etl_pipeline import run_local_etl
        rep = run_local_etl(export_parquet=True)
    else:
        rep = json.loads(summary_path.read_text(encoding="utf-8"))

    ds_path = REPORTS_DIR / "ds_modeling_report.json"
    if not ds_path.exists():
        from src.ds_modeling import train_dsa_models
        ds_rep = train_dsa_models()
    else:
        ds_rep = json.loads(ds_path.read_text(encoding="utf-8"))

    disp_path = REPORTS_DIR / "dispatch_policy_summary.json"
    if not disp_path.exists():
        from src.decision_engine import UberFleetDecisionEngine
        disp_rep = UberFleetDecisionEngine().summarize_hourly_dispatch_policy()
    else:
        disp_rep = json.loads(disp_path.read_text(encoding="utf-8"))

    stat_path = REPORTS_DIR / "statistical_analysis_report.json"
    if not stat_path.exists():
        from src.statistical_analysis import run_statistical_analysis
        stat_rep = run_statistical_analysis(export_figure=True)
    else:
        stat_rep = json.loads(stat_path.read_text(encoding="utf-8"))

    dq = rep["data_quality"]
    kpis = rep["kpis"]
    fp = ds_rep["fare_prediction"]
    tp = ds_rep["high_tip_propensity"]
    inf = stat_rep["inferential_tests"]
    desc_rows = "".join(
        f"<tr><td><code>{col}</code></td><td><strong>{v['median']}</strong></td>"
        f"<td>[{v['median_ci95'][0]}, {v['median_ci95'][1]}]</td>"
        f"<td>{v['iqr']}</td><td>{v['mean']}</td><td>{v['skewness']}</td>"
        f"<td>{v['p95']}</td><td>{v['normality_p_value']}</td></tr>"
        for col, v in stat_rep["descriptive_statistics"].items()
    )

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Uber TLC Lakehouse &amp; Data Quality Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    :root {{ --bg:#0b1220; --card:#111a2e; --border:#253659; --text:#e2e8f0; --muted:#94a3b8; --teal:#14b8a6; --sky:#38bdf8; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ font-family:Inter,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
    .header {{ background:linear-gradient(135deg,#0f172a,#1e293b); border:1px solid var(--border); border-radius:14px; padding:20px 24px; margin-bottom:20px; }}
    .header h1 {{ font-size:1.5rem; margin-bottom:6px; }}
    .header p {{ color:var(--muted); font-size:0.9rem; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin-bottom:20px; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
    .kpi-label {{ font-size:0.76rem; color:var(--muted); text-transform:uppercase; }}
    .kpi-val {{ font-size:1.55rem; font-weight:700; margin-top:4px; }}
    .kpi-sub {{ font-size:0.78rem; color:var(--teal); margin-top:4px; }}
    .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; margin-bottom:18px; }}
    .panel {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }}
    .panel h3 {{ font-size:1rem; margin-bottom:12px; color:var(--sky); }}
  </style>
</head>
<body>
  <div class="header">
    <h1>🚕 Uber TLC Star-Schema Lakehouse &amp; Data Quality Cockpit</h1>
    <p>Lead Architect: <strong>Guillén Concepción</strong> (Senior Data Scientist &amp; MLOps Engineer) • Parquet Warehouse + DQ Quarantine</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Viajes Válidos (Pass Rate)</div>
      <div class="kpi-val">{dq['clean_rows']:,}</div>
      <div class="kpi-sub">{dq['pass_rate_pct']}% válidos ({dq['quarantined_rows']:,} en cuarentena)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Ingresos Totales</div>
      <div class="kpi-val">${kpis['total_revenue_usd']:,.2f}</div>
      <div class="kpi-sub">Propinas: ${kpis['total_tips_usd']:,.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Tarifa Mediana (IQR)</div>
      <div class="kpi-val">${kpis['fare_amount_stats']['median']}</div>
      <div class="kpi-sub">IQR: ${kpis['fare_amount_stats']['iqr']} • P95: ${kpis['fare_amount_stats']['p95']}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Distancia / Duración Mediana</div>
      <div class="kpi-val">{kpis['trip_distance_stats']['median']} mi</div>
      <div class="kpi-sub">{kpis['trip_duration_min_stats']['median']} min (IQR: {kpis['trip_duration_min_stats']['iqr']} min)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Modelo Tarifa (GroupKFold + CQR)</div>
      <div class="kpi-val">R² = {fp['oof_r2']:.3f}</div>
      <div class="kpi-sub">MAE: ${fp['oof_mae_usd']} • Cobertura 90%: {fp['empirical_90_coverage_pct']}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Propensión Alta Propina (≥15%)</div>
      <div class="kpi-val">AUC = {tp['oof_roc_auc']:.3f}</div>
      <div class="kpi-sub">F1: {tp['oof_f1']:.3f} • Anomalías IF: {ds_rep['anomaly_detection']['flagged_anomalies_pct']}%</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>📈 Demanda e Ingresos por Hora de Recogida</h3>
      <div id="hour-chart" style="height:310px;"></div>
    </div>
    <div class="panel">
      <h3>💳 Ingresos y Propina Mediana (%) por Método de Pago</h3>
      <div id="pay-chart" style="height:310px;"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>🛡️ Auditoría de Calidad de Datos (Anomalías Detectadas)</h3>
      <div id="dq-chart" style="height:300px;"></div>
    </div>
    <div class="panel">
      <h3>🏷️ Distribución por Tarifa (Ratecode)</h3>
      <div id="rate-chart" style="height:300px;"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>🧠 Importancia de Variables (Permutation Importance · Tarifa)</h3>
      <div id="imp-chart" style="height:300px;"></div>
    </div>
    <div class="panel">
      <h3>🚕 Yield Mediano por Milla ($/mi) &amp; Estrategia de Despacho Horaria</h3>
      <div id="dispatch-chart" style="height:300px;"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>📐 Variables Más Significativas vs. Tarifa Total (Spearman ρ_S)</h3>
      <div id="spearman-chart" style="height:310px;"></div>
    </div>
    <div class="panel">
      <h3>🧪 Pruebas de Hipótesis No Paramétricas (α = 0.05)</h3>
      <ul style="list-style:none; font-size:0.88rem; line-height:1.8; color:#cbd5e1;">
        <li>• <strong>Mann-Whitney U (Hora Pico vs. Valle $/mi):</strong> Mediana <code>${inf['mann_whitney_peak_vs_offpeak_rev_per_mile']['peak_median_usd_mi']}</code> vs <code>${inf['mann_whitney_peak_vs_offpeak_rev_per_mile']['offpeak_median_usd_mi']}</code> (p = <code>{inf['mann_whitney_peak_vs_offpeak_rev_per_mile']['p_value']}</code>)</li>
        <li>• <strong>Mann-Whitney U (Tarjeta vs. Efectivo Total):</strong> Mediana <code>${inf['mann_whitney_credit_card_vs_cash_total']['credit_card_median_usd']}</code> vs <code>${inf['mann_whitney_credit_card_vs_cash_total']['cash_median_usd']}</code> (p = <code>{inf['mann_whitney_credit_card_vs_cash_total']['p_value']}</code>)</li>
        <li>• <strong>Kruskal-Wallis H (Tarifas Ratecode):</strong> H = <code>{inf['kruskal_wallis_rate_code_total']['h_statistic']:,.2f}</code> (p = <code>{inf['kruskal_wallis_rate_code_total']['p_value']}</code>)</li>
        <li>• <strong>Kruskal-Wallis H (Yield Horario $/mi):</strong> H = <code>{inf['kruskal_wallis_hourly_rev_per_mile']['h_statistic']:,.2f}</code> (p = <code>{inf['kruskal_wallis_hourly_rev_per_mile']['p_value']}</code>)</li>
        <li>• <strong>Chi-Cuadrado (Pago vs. Alta Propina ≥15%):</strong> χ² = <code>{inf['chi2_payment_type_vs_high_tip']['chi2_statistic']:,.2f}</code>, V de Cramér = <code>{inf['chi2_payment_type_vs_high_tip']['cramers_v']}</code> (p = <code>{inf['chi2_payment_type_vs_high_tip']['p_value']}</code>)</li>
      </ul>
    </div>
  </div>

  <div class="panel" style="margin-bottom:18px; overflow-x:auto;">
    <h3>📊 Estadística Descriptiva Robusta (Mediana, IC 95% Bootstrap, IQR, Asimetría y Normalidad K²)</h3>
    <table style="width:100%; border-collapse:collapse; font-size:0.84rem; text-align:left;">
      <thead><tr style="border-bottom:1px solid #253659; color:#94a3b8;"><th>Variable</th><th>Mediana</th><th>IC 95% Mediana</th><th>IQR</th><th>Media</th><th>Asimetría</th><th>P95</th><th>Normalidad p</th></tr></thead>
      <tbody>{desc_rows}</tbody>
    </table>
  </div>

  <script>
    const BY_HOUR = {json.dumps(rep['by_pickup_hour'])};
    const BY_PAY = {json.dumps(rep['by_payment_type'])};
    const BY_RATE = {json.dumps(rep['by_rate_code'])};
    const DQ = {json.dumps(dq)};
    const TOP_FEATS = {json.dumps(ds_rep['top_features'])};
    const HOURLY_POL = {json.dumps(disp_rep['hourly_policy'])};
    const SIG_VARS = {json.dumps([v for v in stat_rep['significant_variables_ranking'] if v['variable'] not in {'fare_amount','tip_amount'}][:8])};
    const REJ_KEYS = Object.keys(DQ.rejection_reasons || {{}});
    const REJ_VALS = REJ_KEYS.map(k => DQ.rejection_reasons[k]);

    Plotly.newPlot('hour-chart', [
      {{ type:'bar', name:'Viajes', x:BY_HOUR.map(r=>r.pick_hour), y:BY_HOUR.map(r=>r.trips), marker:{{color:'#38bdf8'}} }}
    ], {{ margin:{{t:15,b:40,l:50,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{title:'Hora (0-23)', color:'#e2e8f0'}}, yaxis:{{title:'Viajes', color:'#e2e8f0', gridcolor:'#1e293b'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('pay-chart', [
      {{ type:'bar', name:'Ingresos ($)', x:BY_PAY.map(r=>r.payment_type_name), y:BY_PAY.map(r=>r.total_revenue_usd), marker:{{color:'#14b8a6'}} }}
    ], {{ margin:{{t:15,b:45,l:60,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{color:'#e2e8f0'}}, yaxis:{{title:'USD ($)', color:'#e2e8f0', gridcolor:'#1e293b'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('dq-chart', [{{
      type:'bar', orientation:'h',
      y:REJ_KEYS,
      x:REJ_VALS,
      marker:{{color:'#f59e0b'}}
    }}], {{ margin:{{t:15,b:40,l:175,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{title:'Registros en Cuarentena', color:'#e2e8f0', gridcolor:'#1e293b'}}, yaxis:{{color:'#e2e8f0'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('rate-chart', [{{
      type:'bar', x:BY_RATE.map(r=>r.rate_code_name), y:BY_RATE.map(r=>r.trips), marker:{{color:'#8b5cf6'}}
    }}], {{ margin:{{t:15,b:55,l:55,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{color:'#e2e8f0'}}, yaxis:{{title:'Viajes', color:'#e2e8f0', gridcolor:'#1e293b'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('imp-chart', [{{
      type:'bar', orientation:'h',
      y:TOP_FEATS.map(f=>f.feature).reverse(),
      x:TOP_FEATS.map(f=>f.importance_mean).reverse(),
      marker:{{color:'#10b981'}}
    }}], {{ margin:{{t:15,b:40,l:140,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{title:'Permutation Importance', color:'#e2e8f0', gridcolor:'#1e293b'}}, yaxis:{{color:'#e2e8f0'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('dispatch-chart', [{{
      type:'bar',
      x:HOURLY_POL.map(h=>h.pick_hour),
      y:HOURLY_POL.map(h=>h.median_rev_per_mile),
      marker:{{color:HOURLY_POL.map(h=>h.recommended_strategy==='HIGH_YIELD_SURGE_ZONE' ? '#f59e0b' : '#38bdf8')}}
    }}], {{ margin:{{t:15,b:40,l:55,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{title:'Hora (0-23)', color:'#e2e8f0'}}, yaxis:{{title:'Mediana $/milla', color:'#e2e8f0', gridcolor:'#1e293b'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('spearman-chart', [{{
      type:'bar', orientation:'h',
      y:SIG_VARS.map(v=>v.variable).reverse(),
      x:SIG_VARS.map(v=>v.spearman_vs_total_amount).reverse(),
      marker:{{color:SIG_VARS.map(v=>v.spearman_vs_total_amount>=0 ? '#14b8a6' : '#ef4444').reverse()}}
    }}], {{ margin:{{t:15,b:40,l:135,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{title:'Spearman ρ_S vs total_amount', color:'#e2e8f0', gridcolor:'#1e293b'}}, yaxis:{{color:'#e2e8f0'}} }}, {{displayModeBar:false}});
  </script>
</body>
</html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    p = generate_uber_dashboard()
    print(f"[Uber Dashboard] Exported to: {p}")
