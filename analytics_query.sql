-- BigQuery Partitioned & Clustered Analytics Mart
-- Eliminates degenerate trip_distance_dim and reduces scan costs via DATE partitioning + clustering.

CREATE OR REPLACE TABLE `uber_data_engineering.tbl_analytics`
PARTITION BY DATE(tpep_pickup_datetime)
CLUSTER BY payment_type_name, rate_code_name AS (
SELECT
  f.trip_id,
  f.VendorID,
  f.tpep_pickup_datetime,
  f.tpep_dropoff_datetime,
  d.pick_hour,
  d.pick_weekday,
  d.is_weekend,
  p.passenger_count,
  f.trip_distance,
  r.rate_code_name,
  pick.pickup_latitude,
  pick.pickup_longitude,
  drop.dropoff_latitude,
  drop.dropoff_longitude,
  pay.payment_type_name,
  f.fare_amount,
  f.extra,
  f.mta_tax,
  f.tip_amount,
  f.tolls_amount,
  f.improvement_surcharge,
  f.total_amount,
  f.trip_duration_min,
  f.tip_pct,
  f.revenue_per_mile
FROM `uber_data_engineering.fact_table` f
JOIN `uber_data_engineering.datetime_dim` d ON f.datetime_id = d.datetime_id
JOIN `uber_data_engineering.passenger_count_dim` p ON p.passenger_count_id = f.passenger_count_id
JOIN `uber_data_engineering.rate_code_dim` r ON r.rate_code_id = f.rate_code_id
JOIN `uber_data_engineering.pickup_location_dim` pick ON pick.pickup_location_id = f.pickup_location_id
JOIN `uber_data_engineering.dropoff_location_dim` drop ON drop.dropoff_location_id = f.dropoff_location_id
JOIN `uber_data_engineering.payment_type_dim` pay ON pay.payment_type_id = f.payment_type_id
);
