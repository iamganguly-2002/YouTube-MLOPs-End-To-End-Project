from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = "/workspace/YouTube-Sentiment-Insights"
AWS_ENV = {
    "AWS_REGION": "ap-southeast-2",
    "AWS_DEFAULT_REGION": "ap-southeast-2",
    "AWS_PROFILE": "default",
    "AWS_CONFIG_FILE": "/home/airflow/.aws/config",
    "AWS_SHARED_CREDENTIALS_FILE": "/home/airflow/.aws/credentials",
}

with DAG(
    dag_id="reddit_sentiment_pipeline",
    description="Download raw sentiment data, version it with DVC, and preprocess it",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["reddit", "sentiment", "data", "dvc"],
) as dag:
    download_raw_data = BashOperator(
        task_id="download_raw_data_from_s3",
        bash_command=(
            f"python {PROJECT_DIR}/src/data/data_ingestion.py "
            "--s3-uri \"${RAW_S3_URI}\" "
            f"--destination {PROJECT_DIR}/data/raw/reddit.csv "
            "--region \"${AWS_REGION}\""
        ),
        env={
            **AWS_ENV,
            "RAW_S3_URI": "s3://reddit-sentiment-mlops-indranil/datasets/reddit.csv",
        },
        append_env=True,
        cwd=PROJECT_DIR,
    )

    version_raw_data = BashOperator(
        task_id="version_raw_data_with_dvc",
        bash_command="mkdir -p .dvc/tmp/cache && dvc add data/raw/reddit.csv && dvc push",
        env=AWS_ENV,
        append_env=True,
        cwd=PROJECT_DIR,
    )

    preprocess_data = BashOperator(
        task_id="preprocess_and_split_data",
        bash_command=(
            "python src/data/data_preprocessing.py "
            "--input data/raw/reddit.csv "
            "--train-output data/processed/train_processed.csv "
            "--test-output data/processed/test_processed.csv "
            "--test-size 0.20 --random-state 42"
        ),
        cwd=PROJECT_DIR,
    )

    version_processed_data = BashOperator(
        task_id="version_processed_data_with_dvc",
        bash_command=(
            "dvc add data/processed/train_processed.csv data/processed/test_processed.csv && "
            "dvc push"
        ),
        env=AWS_ENV,
        append_env=True,
        cwd=PROJECT_DIR,
    )

    download_raw_data >> version_raw_data >> preprocess_data >> version_processed_data
