import numpy as np
import pandas as pd

if 'transformer' not in globals():
    from mage_ai.data_preparation.decorators import transformer
if 'test' not in globals():
    from mage_ai.data_preparation.decorators import test

# NYC TLC Bounding Box (Manhattan, Brooklyn, Queens, Bronx, Staten Island + EWR/JFK)
NYC_LAT_MIN, NYC_LAT_MAX = 40.40, 41.05
NYC_LON_MIN, NYC_LON_MAX = -74.35, -73.65


def classify_anomalies(df: pd.DataFrame) -> pd.Series:
    """Assign deterministic Data Quality rejection reason per row (empty string = valid)."""
    reasons = pd.Series("", index=df.index, dtype=object)

    null_island = (
        (df['pickup_latitude'] == 0)
        | (df['pickup_longitude'] == 0)
        | (df['dropoff_latitude'] == 0)
        | (df['dropoff_longitude'] == 0)
    )
    out_of_bbox = ~null_island & (
        ~df['pickup_latitude'].between(NYC_LAT_MIN, NYC_LAT_MAX)
        | ~df['pickup_longitude'].between(NYC_LON_MIN, NYC_LON_MAX)
        | ~df['dropoff_latitude'].between(NYC_LAT_MIN, NYC_LAT_MAX)
        | ~df['dropoff_longitude'].between(NYC_LON_MIN, NYC_LON_MAX)
    )
    bad_fare = (df['fare_amount'] <= 0) | (df['total_amount'] <= 0)
    bad_dist = df['trip_distance'] <= 0
    bad_pax = df['passenger_count'] <= 0
    bad_time = df['tpep_dropoff_datetime'] < df['tpep_pickup_datetime']

    reasons = reasons.mask(bad_time & (reasons == ""), "NEGATIVE_DURATION")
    reasons = reasons.mask(bad_pax & (reasons == ""), "INVALID_PASSENGERS")
    reasons = reasons.mask(bad_fare & (reasons == ""), "NON_POSITIVE_FARE")
    reasons = reasons.mask(bad_dist & (reasons == ""), "ZERO_OR_NEG_DISTANCE")
    reasons = reasons.mask(null_island & (reasons == ""), "NULL_ISLAND_COORDS")
    reasons = reasons.mask(out_of_bbox & (reasons == ""), "OUT_OF_NYC_BBOX")
    return reasons


@transformer
def transform(df, *args, **kwargs):
    """
    Build a normalized, production-grade Star Schema:
    - Quarantines invalid/out-of-NYC-bbox rows with explicit `rejection_reason`.
    - Keeps `trip_distance` directly on `fact_table` (eliminates degenerate float dim).
    - Uses hourly `datetime_dim` (`date_hour`) and 4-decimal quantized `location_dim` (~11m grid).
    - Enforces `validate="many_to_one"` on every dimension join.
    """
    raw = df.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    raw['tpep_pickup_datetime'] = pd.to_datetime(raw['tpep_pickup_datetime'])
    raw['tpep_dropoff_datetime'] = pd.to_datetime(raw['tpep_dropoff_datetime'])

    raw['rejection_reason'] = classify_anomalies(raw)
    quarantine_trips = raw.loc[raw['rejection_reason'] != ""].copy().reset_index(drop=True)
    clean_df = raw.loc[raw['rejection_reason'] == ""].drop(columns=['rejection_reason']).reset_index(drop=True)

    clean_df['trip_id'] = clean_df.index
    clean_df['pickup_hour_ts'] = clean_df['tpep_pickup_datetime'].dt.floor('h')
    clean_df['pick_lat_q'] = clean_df['pickup_latitude'].round(4)
    clean_df['pick_lon_q'] = clean_df['pickup_longitude'].round(4)
    clean_df['drop_lat_q'] = clean_df['dropoff_latitude'].round(4)
    clean_df['drop_lon_q'] = clean_df['dropoff_longitude'].round(4)

    # Derived operational KPIs
    clean_df['trip_duration_min'] = (
        (clean_df['tpep_dropoff_datetime'] - clean_df['tpep_pickup_datetime']).dt.total_seconds() / 60.0
    ).round(2)
    clean_df['tip_pct'] = np.where(
        clean_df['fare_amount'] > 0,
        (clean_df['tip_amount'] / clean_df['fare_amount']) * 100.0,
        0.0,
    ).round(2)
    clean_df['revenue_per_mile'] = (clean_df['total_amount'] / clean_df['trip_distance']).round(2)

    # Normalized hourly datetime dimension (high compression vs per-second pairs)
    datetime_dim = clean_df[['pickup_hour_ts']].drop_duplicates().sort_values('pickup_hour_ts').reset_index(drop=True)
    datetime_dim['datetime_id'] = datetime_dim.index
    datetime_dim['pick_hour'] = datetime_dim['pickup_hour_ts'].dt.hour
    datetime_dim['pick_day'] = datetime_dim['pickup_hour_ts'].dt.day
    datetime_dim['pick_month'] = datetime_dim['pickup_hour_ts'].dt.month
    datetime_dim['pick_year'] = datetime_dim['pickup_hour_ts'].dt.year
    datetime_dim['pick_weekday'] = datetime_dim['pickup_hour_ts'].dt.weekday
    datetime_dim['is_weekend'] = datetime_dim['pick_weekday'] >= 5
    datetime_dim = datetime_dim[
        ['datetime_id', 'pickup_hour_ts', 'pick_hour', 'pick_day', 'pick_month', 'pick_year', 'pick_weekday', 'is_weekend']
    ]

    passenger_count_dim = clean_df[['passenger_count']].drop_duplicates().sort_values('passenger_count').reset_index(drop=True)
    passenger_count_dim['passenger_count_id'] = passenger_count_dim.index
    passenger_count_dim = passenger_count_dim[['passenger_count_id', 'passenger_count']]

    rate_code_type = {
        1: "Standard rate",
        2: "JFK",
        3: "Newark",
        4: "Nassau or Westchester",
        5: "Negotiated fare",
        6: "Group ride",
    }
    rate_code_dim = clean_df[['RatecodeID']].drop_duplicates().sort_values('RatecodeID').reset_index(drop=True)
    rate_code_dim['rate_code_id'] = rate_code_dim.index
    rate_code_dim['rate_code_name'] = rate_code_dim['RatecodeID'].map(rate_code_type).fillna("Other")
    rate_code_dim = rate_code_dim[['rate_code_id', 'RatecodeID', 'rate_code_name']]

    pickup_location_dim = clean_df[['pick_lat_q', 'pick_lon_q']].drop_duplicates().reset_index(drop=True)
    pickup_location_dim['pickup_location_id'] = pickup_location_dim.index
    pickup_location_dim = pickup_location_dim.rename(columns={'pick_lat_q': 'pickup_latitude', 'pick_lon_q': 'pickup_longitude'})
    pickup_location_dim = pickup_location_dim[['pickup_location_id', 'pickup_latitude', 'pickup_longitude']]

    dropoff_location_dim = clean_df[['drop_lat_q', 'drop_lon_q']].drop_duplicates().reset_index(drop=True)
    dropoff_location_dim['dropoff_location_id'] = dropoff_location_dim.index
    dropoff_location_dim = dropoff_location_dim.rename(columns={'drop_lat_q': 'dropoff_latitude', 'drop_lon_q': 'dropoff_longitude'})
    dropoff_location_dim = dropoff_location_dim[['dropoff_location_id', 'dropoff_latitude', 'dropoff_longitude']]

    payment_type_name = {
        1: "Credit card",
        2: "Cash",
        3: "No charge",
        4: "Dispute",
        5: "Unknown",
        6: "Voided trip",
    }
    payment_type_dim = clean_df[['payment_type']].drop_duplicates().sort_values('payment_type').reset_index(drop=True)
    payment_type_dim['payment_type_id'] = payment_type_dim.index
    payment_type_dim['payment_type_name'] = payment_type_dim['payment_type'].map(payment_type_name).fillna("Other")
    payment_type_dim = payment_type_dim[['payment_type_id', 'payment_type', 'payment_type_name']]

    fact_table = (
        clean_df.merge(passenger_count_dim, on='passenger_count', validate='many_to_one')
        .merge(rate_code_dim, on='RatecodeID', validate='many_to_one')
        .merge(
            pickup_location_dim,
            left_on=['pick_lat_q', 'pick_lon_q'],
            right_on=['pickup_latitude', 'pickup_longitude'],
            validate='many_to_one',
        )
        .merge(
            dropoff_location_dim,
            left_on=['drop_lat_q', 'drop_lon_q'],
            right_on=['dropoff_latitude', 'dropoff_longitude'],
            validate='many_to_one',
        )
        .merge(datetime_dim, on='pickup_hour_ts', validate='many_to_one')
        .merge(payment_type_dim, on='payment_type', validate='many_to_one')
        [
            [
                'trip_id', 'VendorID', 'tpep_pickup_datetime', 'tpep_dropoff_datetime',
                'datetime_id', 'passenger_count_id', 'rate_code_id', 'store_and_fwd_flag',
                'pickup_location_id', 'dropoff_location_id', 'payment_type_id',
                'trip_distance', 'fare_amount', 'extra', 'mta_tax', 'tip_amount',
                'tolls_amount', 'improvement_surcharge', 'total_amount',
                'trip_duration_min', 'tip_pct', 'revenue_per_mile',
            ]
        ]
    )

    return {
        "datetime_dim": datetime_dim,
        "passenger_count_dim": passenger_count_dim,
        "rate_code_dim": rate_code_dim,
        "pickup_location_dim": pickup_location_dim,
        "dropoff_location_dim": dropoff_location_dim,
        "payment_type_dim": payment_type_dim,
        "fact_table": fact_table,
        "quarantine_trips": quarantine_trips,
    }


@test
def test_output(output, *args) -> None:
    """Validate normalized Star Schema completeness and quarantine lineage."""
    assert output is not None, 'The output is undefined'
    assert 'fact_table' in output and len(output['fact_table']) > 0
    assert 'trip_id' in output['fact_table'].columns
    assert 'quarantine_trips' in output
