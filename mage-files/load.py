import os
from os import path
from mage_ai.data_preparation.repo_manager import get_repo_path
from mage_ai.io.bigquery import BigQuery
from mage_ai.io.config import ConfigFileLoader
from pandas import DataFrame

if 'data_exporter' not in globals():
    from mage_ai.data_preparation.decorators import data_exporter


@data_exporter
def export_data_to_big_query(data, **kwargs) -> None:
    """
    Export normalized Star Schema & Quarantine tables to BigQuery using
    environment-configured GCP_PROJECT_ID, BQ_DATASET, and BQ_WRITE_MODE.
    """
    config_path = path.join(get_repo_path(), 'io_config.yaml')
    config_profile = os.getenv('MAGE_BQ_PROFILE', 'default')
    project_id = os.getenv('GCP_PROJECT_ID', 'your-gcp-project-id')
    dataset = os.getenv('BQ_DATASET', 'uber_data_engineering')
    write_mode = os.getenv('BQ_WRITE_MODE', 'replace')  # 'replace' or 'append'

    bq = BigQuery.with_config(ConfigFileLoader(config_path, config_profile))
    for key, value in data.items():
        table_id = f'{project_id}.{dataset}.{key}'
        df_out = DataFrame(value)
        bq.export(
            df_out,
            table_id,
            if_exists=write_mode,
        )
