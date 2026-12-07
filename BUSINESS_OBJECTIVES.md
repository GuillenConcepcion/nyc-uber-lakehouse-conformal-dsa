# 🎯 10 Objetivos de Negocio & Gobernanza MLOps — Uber TLC Lakehouse (DSA)

**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) • [GitHub](https://github.com/GuillenConcepcion) • `guillenconcepcion@gmail.com`  
**Marco Metodológico:** **CoNVO** (*Context, Need, Vision, Outcome*) + KPIs verificados sobre `98,514` viajes limpios y `1,486` anomalías en cuarentena.

---

## Matriz Ejecutiva de Objetivos Estratégicos

| # | Objetivo de Negocio | Palanca Analítica / Técnica | KPI Baseline Observado | Meta & Evidencia Verificada en Código |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Garantizar Integridad Financiera y Linaje de Datos (*Zero Silent Corruption*)** | Cuarentena automatizada con Bounding Box NYC y `rejection_reason` ([`mage-files/transform.py`](mage-files/transform.py)) | `100,000` filas crudas con `1,486` registros corruptos (`1.49%`) | **`98.51%` pass rate** (`98,514` válidos) y **`100%` de rechazos auditados** en `quarantine_trips.parquet` (`801` Null-Island, `538` dist $\le 0$, `101` tarifa $\le 0$, `43` fuera de NYC, `3` pax $\le 0$). |
| **2** | **Optimizar Costos Cloud (FinOps) y Latencia de Consultas en BigQuery** | Star Schema normalizado + `PARTITION BY DATE` + `CLUSTER BY` ([`analytics_query.sql`](analytics_query.sql)) | `datetime_dim` ~98k filas (1:1) y tabla degenerada `trip_distance_dim` | Compresión de `datetime_dim` a **`15` filas**, eliminación de `trip_distance_dim` y `validate="many_to_one"` en todos los *joins*. |
| **3** | **Maximizar el Rendimiento por Milla en Zonas Urbanas de Alta Rotación** | Análisis Casuístico por distancia + Estrategia de Despacho ([`src/casuistic_analysis.py`](src/casuistic_analysis.py)) | Ticket mediano `$9.50` (`IQR = $8.50`) | Micro-viajes ($\le 1.5\text{ mi}$, **`44.84%`** de la demanda) alcanzan **`$9.07/mi`** (2.48x vs. aeropuerto), habilitando priorización `HIGH_YIELD_SURGE_ZONE`. |
| **4** | **Capturar y Proteger Ingresos de Alto Ticket en Rutas Aeroportuarias (`JFK / Newark`)** | Segmentación por `rate_code_name` + OLS-HC3 ([`src/decision_engine.py`](src/decision_engine.py)) | `2.40%` del volumen (`2,368` viajes) | Aportan **`$160,818.32`** (~`10%` del ingreso total) con mediana **`$68.34`** y prima estructural de **`+$3.44`** ($p = 0.020$), gestionados vía `AIRPORT_PREMIUM_QUEUE`. |
| **5** | **Capitalizar la Prima de Congestión en Horas Pico (`7–9h, 17–19h`)** | Contraste Mann-Whitney $U$ + Cinemática Velocidad/Yield ([`src/statistical_analysis.py`](src/statistical_analysis.py)) | `31,588` viajes en hora pico (`32.06%`) | Yield significativamente mayor en pico (**`$7.10/mi` vs. `$6.78/mi`**, $p = 1.41 \times 10^{-87}$; Kruskal-Wallis horario $H = 11,304.85$). |
| **6** | **Impulsar la Digitalización de Pagos (*Cash-to-Card*) para Visibilidad de Propinas** | Prueba $\chi^2$ + V de Cramér + Logit MLE ([`CASUISTIC_AND_MATHEMATICAL_ANALYSIS.md`](CASUISTIC_AND_MATHEMATICAL_ANALYSIS.md)) | `33.13%` pagos en `Cash` con `0.00%` propina registrada | `Credit Card` (`66.73%`) logra **`81.73%`** de propina $\ge 15\%$ y ticket mediano **`$12.96` vs. `$9.80`** ($\chi^2 = 58,918.86$, **$V = 0.7734$**). |
| **7** | **Reducir Disputas Tarifarias mediante Cotizaciones con Incertidumbre Cuantificada** | `HistGradientBoostingRegressor` + Split-Conformal 90% ([`src/ds_modeling.py`](src/ds_modeling.py)) | RMSE lineal OLS-HC3 = `$4.813` (`R² = 0.8745`) | **`OOF R² = 0.9621`**, **`MAE = $0.95`**, bandas **`±$2.11`** con **cobertura empírica exacta del `90.0%`** bajo `GroupKFold`. |
| **8** | **Focalizar Incentivos de Conductores en Viajes de Alta Propensión a Propina** | Clasificador `HistGradientBoostingClassifier` (`tip_pct >= 15%`) | Tasa base `54.78%` | **`OOF ROC-AUC = 0.8982`** y **`F1 = 0.9002`**, permitiendo predecir `high_tip_probability` en tiempo real antes de asignar unidad. |
| **9** | **Detectar Anomalías Operativas y Errores de Taxímetro en Tiempo Real** | `IsolationForest(contamination=0.02)` + Cohorte Yield Extremo | `977` viajes (`0.99%`) superan `$20/milla` | Detección automatizada del **`2.0%`** de viajes atípicos para auditoría de taxímetro, fraudes o cobros erróneos. |
| **10** | **Operacionalizar Decisiones Prescriptivas con Observabilidad MLOps Continua** | API FastAPI + Monitor PSI + Suite `pytest` ([`src/api.py`](src/api.py), [`tests/test_uber_etl.py`](tests/test_uber_etl.py)) | Pipeline manual sin API ni pruebas | Serving `/dispatch/recommend` y `/predict-fare-tip`, monitor `/monitoring/drift` (PSI) y **`6/6` pruebas automatizadas pasando**. |

---

## Síntesis Directiva (Valor Esperado para el Negocio)

1. **P&L / Ingresos (`$1,605,406.56` auditados):** El motor combina **rotación urbana de alto yield (`$9.07/mi`)** con **captura aeroportuaria de alto ticket (`$68.34`)**, respaldado por predicciones de tarifa con error medio inferior a **`$1` (`MAE = $0.95`)**.
2. **Riesgo & Gobernanza:** El **100% de las transformaciones** valida cardinalidad (`many_to_one`), respeta un *Bounding Box* geográfico estricto y separa datos corruptos sin contaminar reportes financieros.
3. **Escalabilidad:** El mismo esquema estrella corre localmente en **Apache Parquet (`<10s`)** y escala a **BigQuery particionado** sin reescribir la lógica de negocio.
