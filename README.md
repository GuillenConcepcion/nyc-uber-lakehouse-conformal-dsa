<div align="center">
  <img src="images/nyc_mobility_lakehouse_banner.png" alt="NYC Mobility Lakehouse & Conformal Pricing Engine Banner" width="100%" />
</div>

# 🚕 NYC Mobility Lakehouse & Conformal Pricing Engine: From Raw TLC Trips to Prescriptive Dispatch

<div align="center">
  <img src="images/guillen_logo.png" alt="Guillen Concepcion Logo" width="100" onerror="this.style.display='none'"/>
  <h3>Odysseus Lakehouse Upgrade — Star Schema, Inferential Statistics, Conformal ML &amp; FastAPI</h3>
  <p><strong>Lead Architect (Auditoría, Refactor &amp; DSA):</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">Guillén Concepción</a> <em>(Senior Data Scientist &amp; MLOps Engineer)</em></p>
  <p>
    <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">LinkedIn</a> •
    <a href="https://github.com/GuillenConcepcion">GitHub</a> •
    <a href="https://github.com/GuillenConcepcion/nyc-uber-lakehouse-conformal-dsa">Repositorio Oficial</a> •
    <a href="mailto:guillenconcepcion@gmail.com">guillenconcepcion@gmail.com</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Clean_Trips-98,514_(98.51%25)-0f766e?style=for-the-badge" alt="Clean Trips"/>
    <img src="https://img.shields.io/badge/Fare_OOF_R²-0.9621_(MAE_$0.95)-1d4ed8?style=for-the-badge" alt="Fare R2"/>
    <img src="https://img.shields.io/badge/Conformal_90%25-90.0%25_Coverage-6d28d9?style=for-the-badge" alt="Conformal"/>
    <img src="https://img.shields.io/badge/Tip_Propensity_AUC-0.8982-0284c7?style=for-the-badge" alt="Tip AUC"/>
    <img src="https://img.shields.io/badge/Pytest_CI-6%2F6_Passed-15803d?style=for-the-badge" alt="Pytest Passed"/>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
    <img src="https://img.shields.io/badge/Apache_Parquet-Warehouse-0ea5e9?style=flat-square" alt="Parquet"/>
    <img src="https://img.shields.io/badge/BigQuery-Partitioned_SQL-4285F4?style=flat-square&logo=googlecloud&logoColor=white" alt="BigQuery"/>
    <img src="https://img.shields.io/badge/Scikit--learn-GroupKFold_%2B_CQR-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
    <img src="https://img.shields.io/badge/SciPy-Non--Parametric_Stats-1e40af?style=flat-square" alt="SciPy"/>
    <img src="https://img.shields.io/badge/FastAPI-Serving_%26_PSI_Drift-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/>
    <img src="https://img.shields.io/badge/Plotly.js-Interactive_Cockpit-3F4F75?style=flat-square" alt="Plotly"/>
  </p>
</div>

---

> **Resumen Ejecutivo:** Evolución integral de un pipeline clásico de Ingeniería de Datos en GCP/Mage (`100,000` registros NYC TLC) hacia una **Data Science Application (DSA)** reproducible en local sobre **Apache Parquet**: Star Schema normalizado, cuarentena auditable (`1,486` anomalías aisladas), **Estadística Descriptiva e Inferencial no paramétrica**, **Modelado Predictivo con Intervalos Conformales al 90%**, **Motor Prescriptivo de Despacho** y **API FastAPI + Dashboard Interactivo**.

---

## 1. Arquitectura End-to-End (ETL + Lakehouse + DSA)

```mermaid
flowchart LR
    A[uber_data.csv<br/>100,000 Viajes] --> B[Extract &amp; DQ Audit<br/>NYC BBox + Anomalías]
    B -->|1,486 Rechazos| Q[(quarantine_trips.parquet<br/>con rejection_reason)]
    B -->|98,514 Válidos| C[Star Schema Normalizado<br/>datetime_dim 15 filas + 4-dec GPS]
    C --> D[(Parquet Warehouse<br/>fact_table + tbl_analytics)]
    D --> E[Estadística Inferencial<br/>Mann-Whitney · Kruskal · χ² · Spearman]
    D --> F[ML + Split-Conformal 90%<br/>GroupKFold + IsolationForest]
    F --> G[Motor Prescriptivo<br/>Dispatch Strategy &amp; P05/P95]
    D --> H[FastAPI &amp; Drift PSI<br/>/predict-fare-tip · /dispatch/recommend · /monitoring/drift]
    E --> I[Dashboard HTML5 Plotly.js<br/>GET /dashboard]
    G --> H
```

* **Proyecto Base Original:** [darshilparmar/uber-etl-pipeline-data-engineering-project](https://github.com/darshilparmar/uber-etl-pipeline-data-engineering-project) (Mage + GCS + BigQuery + Looker Studio — [`architecture.jpg`](architecture.jpg)).
* **Data Model Corregido ([`DATA_MODEL.md`](DATA_MODEL.md)):** Star Schema normalizado (`trip_id` PK, `datetime_dim` horaria de `15` filas, coordenadas cuantizadas a 4 decimales, sin `trip_distance_dim` degenerada) + tabla `quarantine_trips.parquet` (`1,486` filas auditadas).
* **10 Objetivos de Negocio (Nivel Senior):** [`BUSINESS_OBJECTIVES.md`](BUSINESS_OBJECTIVES.md) *(Matriz ejecutiva CoNVO con KPIs financieros, FinOps, ML Conformal y MLOps)*.
* **Análisis Casuístico & Modelos Matemáticos:** [`CASUISTIC_AND_MATHEMATICAL_ANALYSIS.md`](CASUISTIC_AND_MATHEMATICAL_ANALYSIS.md) *(6 cohortes reales, OLS-HC3 `R²=0.8745` + VIF `<1.7`, Logit MLE `Pseudo-R²=0.541`)*.
* **Dataset:** NYC TLC Yellow Taxi Trip Records ([TLC Data Dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf)).

![Data Model Star Schema Corregido](reports/figures/uber_star_schema_data_model.png)

---

## 2. Auditoría Técnica &amp; Correcciones Aplicadas (P0 → P2)

| Prioridad | Hallazgo en Código Original | Solución Implementada |
| :---: | :--- | :--- |
| **P0** | `analytics_query.sql` seleccionaba `f.trip_id`, pero `mage-files/transform.py` no lo creaba. | Generado *surrogate key* `trip_id` en [`mage-files/transform.py`](mage-files/transform.py) y sincronizado en [`analytics_query.sql`](analytics_query.sql). |
| **P0** | Dimensiones degeneradas 1:1 (`trip_distance_dim` float, `datetime_dim` al segundo). | Eliminada `trip_distance_dim` (métrica directa en `fact_table`), normalizada `datetime_dim` a granularidad horaria (**`15` filas**) y coordenadas cuantizadas a `4` decimales (~11 m) con `validate="many_to_one"`. |
| **P0** | Sin control de anomalías ni linaje de rechazos. | Validación de **Bounding Box NYC** (`40.40–41.05`, `-74.35–-73.65`) y cuarentena persistida en `quarantine_trips.parquet` (**`1,486` filas**: `801` `NULL_ISLAND_COORDS`, `538` `ZERO_OR_NEG_DISTANCE`, `101` `NON_POSITIVE_FARE`, `43` `OUT_OF_NYC_BBOX`, `3` `INVALID_PASSENGERS`). |
| **P1** | BigQuery sin particionamiento y configuración hardcodeada. | Añadidos `PARTITION BY DATE(tpep_pickup_datetime)` y `CLUSTER BY payment_type_name, rate_code_name` en [`analytics_query.sql`](analytics_query.sql); variables `GCP_PROJECT_ID`, `BQ_DATASET` y `BQ_WRITE_MODE` en [`mage-files/load.py`](mage-files/load.py). |
| **P1/P2** | `sudo pip3` global en `commands.txt`, sin `.gitignore` ni pruebas SQL. | Añadidos [`.gitignore`](.gitignore), entorno virtual en [`commands.txt`](commands.txt) y **6 pruebas automatizadas** en [`tests/test_uber_etl.py`](tests/test_uber_etl.py) incluyendo contrato SQL en memoria con `sqlite3`. |

---

## 3. Análisis Estadístico Descriptivo e Inferencial ([`src/statistical_analysis.py`](src/statistical_analysis.py))

Las pruebas de normalidad **D'Agostino-Pearson ($p &lt; 0.05$)** confirman asimetría positiva en todas las variables continuas, por lo que los KPIs se reportan mediante **Mediana, IQR e IC 95% Bootstrap**:

* **Ingresos Totales (`98,514` viajes limpios):** **`$1,605,406.56`** (`$183,622.42` en propinas).
* **Tarifa (`fare_amount`):** Mediana **`$9.50`** | IQR **`$8.50`** | P95 **`$36.00`** *(Media: `$13.17`)*.
* **Distancia / Duración:** Mediana **`1.68 mi`** (`IQR = 2.20 mi`) | Mediana **`11.53 min`** (`IQR = 11.90 min`).
* **Pruebas de Hipótesis ($\alpha = 0.05$):**
  * **Mann-Whitney $U$ (Hora Pico vs. Valle en `$/mi`):** `$7.10/mi` vs. `$6.78/mi` ($p = 1.41 \times 10^{-87}$).
  * **Mann-Whitney $U$ (Tarjeta vs. Efectivo en `total_amount`):** `$12.96` vs. `$9.80` ($p &lt; 10^{-300}$).
  * **Kruskal-Wallis $H$:** Diferencias significativas por *Ratecode* ($H = 7,177.31$) y por Hora ($H = 11,304.85$).
  * **Chi-Cuadrado + V de Cramér (Método de pago vs. Propina Alta $\ge 15\%$):** $\chi^2 = 58,918.86$, **$V = 0.7734$** ($p = 0.0$).
* **Top Variables Significativas (Spearman $\rho_S$ vs. `total_amount`):** `fare_amount` (`0.9822`), `trip_duration_min` (`0.9267`), `trip_distance` (`0.9156`), `tip_amount` (`0.5446`), `rate_code_id` (`0.2697`).

![Artefacto Visual de Variables Significativas](reports/figures/uber_significant_variables_artifact.png)

---

## 4. Capa Predictiva, Conformal &amp; Prescriptiva (DSA)

* **Modelado ML sin Fuga ([`src/ds_modeling.py`](src/ds_modeling.py), `GroupKFold(5, groups=datetime_id)`):**
  * **Tarifa Total (`HistGradientBoostingRegressor` + Split-Conformal 90%):** **`OOF R² = 0.9621`** | **`MAE = $0.95`** | Semi-ancho 90% = **`±$2.11`** | **Cobertura empírica = `90.0%`**.
  * **Propensión Alta Propina (`tip_pct >= 15%`):** **`OOF ROC-AUC = 0.8982`** | **`F1 = 0.9002`**.
  * **Anomalías (`IsolationForest`):** `2.0%` señalizadas.
* **Motor Prescriptivo de Despacho ([`src/decision_engine.py`](src/decision_engine.py)):** Clasifica viajes en `AIRPORT_PREMIUM_QUEUE`, `HIGH_YIELD_SURGE_ZONE` o `STANDARD_CRUISE` con bandas `[P05, P95]` y política sobre `15` franjas horarias.
* **API FastAPI &amp; Dashboard ([`src/api.py`](src/api.py), [`src/dashboard.py`](src/dashboard.py)):**
  * `GET /dashboard` → Cockpit HTML5 interactivo ([`reports/uber_analytics_dashboard.html`](reports/uber_analytics_dashboard.html)).
  * `POST /predict-fare-tip` &amp; `POST /dispatch/recommend` → Inferencia en tiempo real con intervalos `[P05, P95]`.
  * `GET /monitoring/drift` → Monitoreo de *Data Drift* mediante **PSI**.

---

## 5. Análisis Casuístico &amp; Modelos Matemáticos ([`CASUISTIC_AND_MATHEMATICAL_ANALYSIS.md`](CASUISTIC_AND_MATHEMATICAL_ANALYSIS.md))

* **6 Cohortes Operativas Reales:** Micro-viajes urbanos ($\le 1.5\text{ mi}$, **`44.84%`** del volumen con yield **`$9.07/mi`**) vs. Rutas Aeroportuarias (`2.40%` del volumen, **`$160,818.32`**, mediana **`$68.34`**) y sesgo MNAR en propinas en efectivo (`0.00%` registradas en `Cash` vs. `81.73%` en `Credit Card`).
* **Modelo 1 — OLS Estructural (HC3 + VIF):** **$R^2 = 0.8745$**, $\text{RMSE} = \$4.813$, **$\text{VIF} \in [1.015, 1.658]$** (`+$3.21/mi`, `+$3.44` aeropuerto, `+$3.00` tarjeta).
* **Modelo 2 — Logit MLE (Propina $\ge 15\%$):** **Pseudo-$R^2$ de McFadden = `0.5410`** (`is_peak_hour` $\text{OR} = 0.8662$, `trip_distance` $\text{OR} = 0.9717$).

![Análisis Casuístico y Modelos Matemáticos](reports/figures/uber_casuistic_mathematical_model.png)

---

## 6. Inicio Rápido y Pruebas (`6/6` Passed)

```powershell
# 1. Pipeline ETL Star Schema + Cuarentena Parquet + Diagrama Data Model
python -m src.etl_pipeline
python -m src.generate_data_model_diagram

# 2. Análisis Estadístico Descriptivo/Inferencial y Casuístico/Matemático
python -m src.statistical_analysis
python -m src.casuistic_analysis

# 3. Entrenamiento ML + Split-Conformal 90% + Motor Prescriptivo
python -m src.ds_modeling
python -m src.decision_engine

# 4. Exportar Dashboard HTML5 y levantar API FastAPI (:8001)
python -m src.dashboard
uvicorn src.api:app --host 127.0.0.1 --port 8001

# 5. Ejecutar suite completa de pruebas (6 tests)
python -m pytest tests/ -v
```
