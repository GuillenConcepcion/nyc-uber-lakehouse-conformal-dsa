# 🗂️ Data Model Corregido — Star Schema Normalizado (Uber TLC Lakehouse)

**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Implementación:** [`mage-files/transform.py`](mage-files/transform.py) • [`analytics_query.sql`](analytics_query.sql) • [`src/etl_pipeline.py`](src/etl_pipeline.py)

---

## 1. Diagrama Entidad-Relación (`erDiagram`)

![Data Model Star Schema Corregido](reports/figures/uber_star_schema_data_model.png)

```mermaid
erDiagram
    fact_table {
        int64 trip_id PK
        int64 datetime_id FK
        int64 passenger_count_id FK
        int64 rate_code_id FK
        int64 pickup_location_id FK
        int64 dropoff_location_id FK
        int64 payment_type_id FK
        int64 VendorID
        string store_and_fwd_flag
        datetime tpep_pickup_datetime
        datetime tpep_dropoff_datetime
        float64 trip_distance
        float64 fare_amount
        float64 total_amount
        float64 trip_duration_min
        float64 tip_pct
        float64 revenue_per_mile
    }

    datetime_dim {
        int64 datetime_id PK
        datetime pickup_hour_ts
        int32 pick_hour
        int32 pick_day
        int32 pick_month
        int32 pick_year
        int32 pick_weekday
        bool is_weekend
    }

    passenger_count_dim {
        int64 passenger_count_id PK
        int64 passenger_count
    }

    rate_code_dim {
        int64 rate_code_id PK
        int64 RatecodeID
        string rate_code_name
    }

    payment_type_dim {
        int64 payment_type_id PK
        int64 payment_type
        string payment_type_name
    }

    pickup_location_dim {
        int64 pickup_location_id PK
        float64 pickup_latitude
        float64 pickup_longitude
    }

    dropoff_location_dim {
        int64 dropoff_location_id PK
        float64 dropoff_latitude
        float64 dropoff_longitude
    }

    quarantine_trips {
        string rejection_reason
        datetime tpep_pickup_datetime
        float64 fare_amount
        float64 trip_distance
    }

    datetime_dim ||--o{ fact_table : "datetime_id (15 -> 98,514)"
    passenger_count_dim ||--o{ fact_table : "passenger_count_id (6 -> 98,514)"
    rate_code_dim ||--o{ fact_table : "rate_code_id (6 -> 98,514)"
    payment_type_dim ||--o{ fact_table : "payment_type_id (4 -> 98,514)"
    pickup_location_dim ||--o{ fact_table : "pickup_location_id (57,259 -> 98,514)"
    dropoff_location_dim ||--o{ fact_table : "dropoff_location_id (67,209 -> 98,514)"
```

---

## 2. Qué se Corrigió frente al Modelo Original (`data_model.jpeg`)

1. **Eliminación de `trip_distance_dim` degenerada:** En el diseño original, cada distancia decimal única (`float`) generaba una fila en una tabla de dimensión. Ahora `trip_distance` vive directamente como **métrica numérica en `fact_table`**.
2. **Normalización de `datetime_dim` (compresión `98k → 15` filas):** En lugar de almacenar pares exactos `(tpep_pickup_datetime, tpep_dropoff_datetime)` al segundo (1:1 con los hechos), `datetime_dim` representa franjas horarias (`pickup_hour_ts`), reduciendo la tabla a **`15` filas** y habilitando particionamiento `PARTITION BY DATE(tpep_pickup_datetime)` en BigQuery.
3. **Adición de `trip_id` PK + Guardrails `validate="many_to_one"`:** Se sincronizó la llave primaria `trip_id` exigida por `analytics_query.sql` y se validó cardinalidad `N:1` en todos los *joins*.
4. **Cuantización Espacial & Bounding Box NYC:** Las coordenadas se redondearon a `4` decimales (~11 metros) y se validaron dentro de `lat ∈ [40.40, 41.05]`, `lon ∈ [-74.35, -73.65]`.
5. **Linaje de Cuarentena (`quarantine_trips.parquet`):** Los **`1,486` registros rechazados** (`1.49%`) se preservan con `rejection_reason` explícito.
