import argparse
import logging
import re
from functools import lru_cache
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split


logger = logging.getLogger("data_preprocessing")
logger.setLevel(logging.INFO)


class DataValidationError(RuntimeError):
    pass


def configure_logging() -> None:
    if logger.handlers:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)


STOPWORD_FALLBACK = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "you", "your", "i", "me", "my", "we", "our", "they", "them", "this",
}


def ensure_nltk_resources() -> None:
    for resource in ("corpora/stopwords", "corpora/wordnet"):
        try:
            nltk.data.find(resource)
        except LookupError:
            logger.info("NLTK resource %s is unavailable; built-in fallback will be used", resource)


@lru_cache(maxsize=None)
def get_stopwords():
    try:
        return set(stopwords.words("english")) - {"not", "but", "however", "no", "yet"}
    except Exception:
        logger.warning("Using fallback stopwords")
        return STOPWORD_FALLBACK


@lru_cache(maxsize=None)
def get_lemmatizer():
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")
        return lemmatizer.lemmatize
    except Exception:
        logger.warning("WordNet unavailable; lemmatization disabled")
        return lambda word: word


def validate_raw_data(df: pd.DataFrame) -> None:
    required_columns = {"clean_comment", "category"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise DataValidationError("Raw dataset is empty")


def preprocess_comment(comment: object) -> str:
    if pd.isna(comment):
        return ""

    text = str(comment).lower().strip()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s!?.,]", "", text)

    stop_words = get_stopwords()
    text = " ".join(word for word in text.split() if word not in stop_words)

    lemmatize = get_lemmatizer()
    return " ".join(lemmatize(word) for word in text.split())


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized["clean_comment"] = normalized["clean_comment"].apply(preprocess_comment)
    return normalized


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    validate_raw_data(df)

    cleaned = df.dropna(subset=["clean_comment", "category"])
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned[cleaned["clean_comment"].astype(str).str.strip() != ""]

    if cleaned.empty:
        raise DataValidationError("Dataset is empty after removing invalid rows")

    return cleaned.reset_index(drop=True)


def preprocess_and_split(
    input_path: str,
    train_output: str,
    test_output: str,
    test_size: float,
    random_state: int,
) -> tuple[Path, Path]:
    ensure_nltk_resources()

    raw_df = pd.read_csv(input_path)
    cleaned_df = clean_data(raw_df)
    normalized_df = normalize_text(cleaned_df)

    train_data, test_data = train_test_split(
        normalized_df,
        test_size=test_size,
        random_state=random_state,
        stratify=normalized_df["category"],
    )

    train_output_path = Path(train_output)
    test_output_path = Path(test_output)
    train_output_path.parent.mkdir(parents=True, exist_ok=True)
    test_output_path.parent.mkdir(parents=True, exist_ok=True)

    train_data.to_csv(train_output_path, index=False)
    test_data.to_csv(test_output_path, index=False)

    logger.info("Saved train data to %s (%d rows)", train_output_path, len(train_data))
    logger.info("Saved test data to %s (%d rows)", test_output_path, len(test_data))

    return train_output_path, test_output_path


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess and split the Reddit sentiment dataset")
    parser.add_argument("--input", default="data/raw/reddit.csv")
    parser.add_argument("--train-output", default="data/processed/train_processed.csv")
    parser.add_argument("--test-output", default="data/processed/test_processed.csv")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    configure_logging()
    args = parse_args().parse_args()
    preprocess_and_split(
        input_path=args.input,
        train_output=args.train_output,
        test_output=args.test_output,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
