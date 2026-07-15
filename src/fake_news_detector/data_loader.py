"""Load and prepare the ISOT fake-news dataset."""

import logging
from pathlib import Path

import pandas as pd

from .config import FAKE_NEWS_PATH, RANDOM_SEED, TRUE_NEWS_PATH


LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = ("title", "text", "subject", "date")
TEXT_COLUMNS: tuple[str, ...] = ("title", "text")


class DatasetValidationError(ValueError):
    """Raised when a dataset file cannot provide the expected ISOT schema."""


def combine_title_and_text(title: object, text: object) -> str:
    """Return title and article text joined exactly as expected by the model."""
    clean_title = "" if title is None else str(title).strip()
    clean_text = "" if text is None else str(text).strip()
    return " ".join(part for part in (clean_title, clean_text) if part)


def _read_news_csv(
    path: Path | str,
    *,
    label: int,
    source_dataset: str,
) -> pd.DataFrame:
    """Read and validate one ISOT CSV file, then add its provenance fields."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist or is not a file: {csv_path}")

    try:
        dataframe = pd.read_csv(
            csv_path,
            encoding="utf-8",
            low_memory=False,
            on_bad_lines="error",
        )
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise DatasetValidationError(f"Could not read dataset file: {csv_path}") from exc

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        missing_names = ", ".join(missing_columns)
        raise DatasetValidationError(
            f"Dataset file {csv_path} is missing required columns: {missing_names}"
        )

    dataframe = dataframe.copy()
    dataframe["label"] = label
    dataframe["source_dataset"] = source_dataset
    LOGGER.info("Loaded %s with shape %s", csv_path, dataframe.shape)
    return dataframe


def load_news_sources(
    fake_path: Path | str = FAKE_NEWS_PATH,
    true_path: Path | str = TRUE_NEWS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the fake and real source files separately."""
    fake_articles = _read_news_csv(
        fake_path,
        label=0,
        source_dataset="fake",
    )
    real_articles = _read_news_csv(
        true_path,
        label=1,
        source_dataset="real",
    )
    return fake_articles, real_articles


def prepare_news_dataset(
    fake_articles: pd.DataFrame,
    real_articles: pd.DataFrame,
    *,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Combine, clean, deduplicate, and reproducibly shuffle loaded articles.

    The ``source_dataset`` column is retained for analysis only. It must not be
    included in model features because it directly identifies the target class.
    """
    combined = pd.concat(
        [fake_articles, real_articles],
        axis=0,
        ignore_index=True,
        sort=False,
    )

    for column in TEXT_COLUMNS:
        combined[column] = combined[column].fillna("").astype(str).str.strip()

    duplicate_count = int(combined.duplicated(subset=list(REQUIRED_COLUMNS)).sum())
    combined = combined.drop_duplicates(
        subset=list(REQUIRED_COLUMNS),
        keep="first",
    ).copy()

    combined["content"] = [
        combine_title_and_text(title, text)
        for title, text in zip(
            combined["title"],
            combined["text"],
            strict=True,
        )
    ]

    combined = combined.sample(frac=1, random_state=random_state).reset_index(drop=True)
    LOGGER.info(
        "Prepared dataset with shape %s after removing %d exact duplicates",
        combined.shape,
        duplicate_count,
    )
    return combined


def load_news_dataset(
    fake_path: Path | str = FAKE_NEWS_PATH,
    true_path: Path | str = TRUE_NEWS_PATH,
    *,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Load both ISOT files and return one cleaned, shuffled dataframe.

    This function performs no train-test splitting. Splitting must happen later,
    before any learned preprocessing step is fitted.
    """
    fake_articles, real_articles = load_news_sources(fake_path, true_path)
    return prepare_news_dataset(
        fake_articles,
        real_articles,
        random_state=random_state,
    )
