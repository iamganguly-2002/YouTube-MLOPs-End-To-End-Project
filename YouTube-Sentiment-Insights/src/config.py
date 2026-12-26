import os


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "reddit-sentiment-training")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "reddit-sentiment-model")

RAW_S3_URI = os.getenv(
    "RAW_S3_URI",
    "s3://reddit-sentiment-mlops-indranil/datasets/reddit.csv",
)
AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")

RAW_DATA_PATH = os.getenv("RAW_DATA_PATH", "data/raw/reddit.csv")
TRAIN_DATA_PATH = os.getenv("TRAIN_DATA_PATH", "data/processed/train_processed.csv")
TEST_DATA_PATH = os.getenv("TEST_DATA_PATH", "data/processed/test_processed.csv")
