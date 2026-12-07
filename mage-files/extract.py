import io
import os
from pathlib import Path
import pandas as pd
import requests

if 'data_loader' not in globals():
    from mage_ai.data_preparation.decorators import data_loader
if 'test' not in globals():
    from mage_ai.data_preparation.decorators import test

DEFAULT_URL = 'https://storage.googleapis.com/uber-data-engineering-project-darshil/uber_data.csv'
LOCAL_CSV = Path(__file__).resolve().parents[1] / 'data' / 'uber_data.csv'

REQUIRED_COLUMNS = {
    'VendorID', 'tpep_pickup_datetime', 'tpep_dropoff_datetime',
    'passenger_count', 'trip_distance', 'pickup_longitude', 'pickup_latitude',
    'RatecodeID', 'dropoff_longitude', 'dropoff_latitude', 'payment_type',
    'fare_amount', 'tip_amount', 'total_amount',
}


@data_loader
def load_data_from_api(*args, **kwargs):
    """
    Extract Uber TLC trip records with local Parquet/CSV fallback,
    HTTP status validation, timeout protection, and header sanitization.
    """
    if LOCAL_CSV.exists() and not kwargs.get('force_remote', False):
        df = pd.read_csv(LOCAL_CSV)
    else:
        url = os.getenv('UBER_SOURCE_URL', DEFAULT_URL)
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        df = pd.read_csv(io.StringIO(response.text), sep=',')

    df.columns = [str(c).strip() for c in df.columns]
    return df


@test
def test_output(output, *args) -> None:
    """Validate non-empty DataFrame and required TLC schema."""
    assert output is not None, 'The output is undefined'
    assert len(output) > 0, 'Extracted DataFrame is empty'
    missing = REQUIRED_COLUMNS - set(output.columns)
    assert not missing, f'Missing required columns: {missing}'
