import argparse
import logging
import os
from pathlib import Path

import boto3


logger = logging.getLogger("data_ingestion")
logger.setLevel(logging.INFO)


class S3RawDataError(RuntimeError):
    pass


def configure_logging() -> None:
    if logger.handlers:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise ValueError("RAW_S3_URI must start with s3://")

    path = s3_uri[5:].split("/", 1)
    if len(path) != 2 or not path[0] or not path[1]:
        raise ValueError("RAW_S3_URI must include a bucket and object key")

    return path[0], path[1]


def download_raw_data(s3_uri: str, destination: str) -> Path:
    bucket, key = parse_s3_uri(s3_uri)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        boto3.client("s3").download_file(bucket, key, str(destination_path))
    except Exception as exc:
        raise S3RawDataError(f"Unable to download s3://{bucket}/{key}") from exc

    if not destination_path.is_file() or destination_path.stat().st_size == 0:
        raise S3RawDataError("Downloaded raw file is missing or empty")

    logger.info("Downloaded %s to %s", s3_uri, destination_path)
    return destination_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the raw Reddit dataset from Amazon S3")
    parser.add_argument("--s3-uri", default=os.getenv("RAW_S3_URI", "s3://reddit-sentiment-mlops-indranil/datasets/reddit.csv"))
    parser.add_argument("--destination", default="data/raw/reddit.csv")
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "ap-southeast-2"))
    return parser


def main() -> None:
    configure_logging()
    args = parse_args().parse_args()
    os.environ.setdefault("AWS_DEFAULT_REGION", args.region)
    download_raw_data(args.s3_uri, args.destination)


if __name__ == "__main__":
    main()
