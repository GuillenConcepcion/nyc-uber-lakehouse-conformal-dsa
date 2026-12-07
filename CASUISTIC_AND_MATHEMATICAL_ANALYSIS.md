# 📐 Análisis Casuístico, Matemático y Estadístico — Uber TLC Lakehouse

**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Base Empírica:** `N = 98,514` viajes válidos + `1,486` registros en cuarentena (`data/warehouse/`)  
**Script Reproducible:** [`src/casuistic_analysis.py`](src/casuistic_analysis.py) • **Datos JSON:** [`reports/casuistic_analysis_report.json`](reports/casuistic_analysis_report.json)

---

## 1. Análisis Casuístico (6 Escenarios Operativos Reales)

| Cohorte / Caso Operativo | Viajes ($n$) | Cuota (%) | Ingresos Totales | Mediana Total (IQR) | Mediana Yield ($/mi) | Tasa Propina ≥ 15% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Caso 1: Micro-viajes Urbanos ($\le 1.5\text{ mi}$)** | `44,177` | `44.84%` | `$379,538.74` | `$8.16` (`$3.16`) | **`$9.07/mi`** | `54.01%` |
| **Caso 2: Rutas Aeroportuarias (`JFK / Newark`)** | `2,368` | `2.40%` | `$160,818.32` | **`$68.34`** (`$11.67`) | `$3.66/mi` | `61.49%` |
| **Caso 3: Pago Electrónico (`Credit Card`)** | `65,737` | `66.73%` | `$1,177,480.29` | `$12.96` (`$10.44`) | `$7.15/mi` | **`81.73%`** |
| **Caso 4: Pago en Efectivo (`Cash`)** | `32,633` | `33.13%` | `$425,563.41` | `$9.80` (`$8.00`) | `$6.46/mi` | **`0.00%`** *(sesgo de registro)* |
| **Caso 5: Congestión Hora Pico (`7–9h, 17–19h`)** | `31,588` | `32.06%` | `$478,514.43` | `$11.76` (`$8.50`) | `$7.10/mi` | `58.90%` |
| **Caso 6: Yield Extremo (`> $20/milla`)** | `977` | `0.99%` | `$11,921.21` | `$6.30` (`$6.00`) | **`$26.50/mi`** | `49.95%` |

### Hallazgos Clave de la Casuística
1. **Paradoja Corta Distancia vs. Aeropuerto:** Los micro-viajes ($\le 1.5\text{ mi}$) aportan el `44.84%` del volumen con un rendimiento por milla (`$9.07/mi`) **2.48 veces superior** a las rutas aeroportuarias (`$3.66/mi`), debido al componente fijo de bajada de bandera.
2. **Sesgo MNAR en Propinas en Efectivo:** El `0.00%` de propina registrada en `Cash` frente al `81.73%` en `Credit Card` no implica ausencia de propinas reales, sino que el taxímetro electrónico no captura pagos manuales en efectivo (*Missing Not At Random*).

---

## 2. Modelo Matemático 1 — Ecuación Estructural de Tarifa (OLS-HC3 + VIF)

Se estima la descomposición marginal del ingreso total $\text{Total}_i$ usando errores estándar robustos a heterocedasticidad (**MacKinnon-White HC3**):

$$\text{Total}_i = \beta_0 + \beta_1 \cdot \text{Distance}_i + \beta_2 \cdot \text{Duration}_i + \beta_3 \cdot \mathbb{I}(\text{CreditCard}_i) + \beta_4 \cdot \mathbb{I}(\text{Airport}_i) + \beta_5 \cdot \mathbb{I}(\text{PeakHour}_i) + \varepsilon_i$$

* **Bondad de Ajuste (`N = 98,514`):** **$R^2 = 0.8745$** | $R^2_{\text{adj}} = 0.8745$ | $\text{RMSE} = \$4.813$.
* **Diagnóstico de Colinealidad:** Todos los factores de inflación de varianza son bajos (**$\text{VIF} \in [1.015, 1.658]$**), descartando multicolinealidad severa.

| Término | Estimador ($\hat{\beta}$) | Error Std (HC3) | Estadístico $t$ | $p$-valor | VIF | Interpretación |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `intercept` | **`+$4.3595`** | `0.2741` | `15.91` | `0.0` | — | Tarifa base efectiva promedio |
| `trip_distance` | **`+$3.2131 / mi`** | `0.1115` | `28.81` | `0.0` | `1.658` | Costo marginal dominante por milla |
| `trip_duration_min` | **`+$0.0050 / min`** | `0.0008` | `6.51` | `7.75e-11` | `1.020` | Prima marginal por tiempo/tráfico |
| `is_credit_card` | **`+$2.9974`** | `0.0527` | `56.86` | `0.0` | `1.015` | Prima capturada por propina electrónica |
| `is_airport` | **`+$3.4416`** | `1.4799` | `2.33` | `0.020` | `1.619` | Recargo/tarifa fija aeroportuaria |
| `is_peak_hour` | `-$0.0214` | `0.0556` | `-0.38` | `0.701` | `1.016` | **No significativo** tras controlar distancia |

---

## 3. Modelo Matemático 2 — Probabilidad de Alta Propina (Logit MLE)

$$\ln\left(\frac{P(\text{Tip}\ge 15\%)}{1 - P(\text{Tip}\ge 15\%)}\right) = \gamma_0 + \gamma_1 \cdot \text{Distance}_i + \gamma_2 \cdot \text{Duration}_i + \gamma_3 \cdot \mathbb{I}(\text{CreditCard}_i) + \gamma_4 \cdot \mathbb{I}(\text{PeakHour}_i)$$

* **Ajuste MLE (`converged = True`):** **Pseudo-$R^2$ de McFadden = `0.5410`**.
* **Efectos Marginales (`Odds Ratios`):**
  * `trip_distance`: $\text{OR} = 0.9717$ (`IC 95%: [0.9671, 0.9763]`, $p = 0.0$) — cada milla adicional reduce ligeramente la probabilidad relativa de propina $\ge 15\%$.
  * `is_peak_hour`: $\text{OR} = 0.8662$ (`IC 95%: [0.8312, 0.9027]`, $p = 8.98 \times 10^{-12}$) — la congestión reduce en ~`13.4%` los *odds* de propina alta.
  * `is_credit_card`: predictor cuasi-determinista por el sesgo de registro de propinas en efectivo.

![Análisis Casuístico y Modelos Matemáticos](reports/figures/uber_casuistic_mathematical_model.png)
