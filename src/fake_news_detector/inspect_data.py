"""Print a compact quality report for the raw ISOT dataset."""

import logging

import pandas as pd

from .config import RANDOM_SEED
from .data_loader import (
    REQUIRED_COLUMNS,
    load_news_sources,
    prepare_news_dataset,
)


def main() -> None:
    """Load the source CSVs and print key dataset-quality measurements."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    fake_articles, real_articles = load_news_sources()
    combined_before_cleaning = pd.concat(
        [fake_articles, real_articles],
        ignore_index=True,
        sort=False,
    )
    prepared_dataset = prepare_news_dataset(fake_articles, real_articles)

    duplicate_columns = list(REQUIRED_COLUMNS)
    duplicate_counts = pd.Series(
        {
            "Fake.csv": int(fake_articles.duplicated(duplicate_columns).sum()),
            "True.csv": int(real_articles.duplicated(duplicate_columns).sum()),
            "Combined": int(
                combined_before_cleaning.duplicated(duplicate_columns).sum()
            ),
        },
        name="exact_duplicates",
    )

    print("\nDataset shapes")
    print(f"Fake.csv before combining: {fake_articles.shape}")
    print(f"True.csv before combining: {real_articles.shape}")
    print(f"Combined before cleaning: {combined_before_cleaning.shape}")
    print(f"Combined after cleaning: {prepared_dataset.shape}")

    print("\nMissing values before cleaning")
    print(combined_before_cleaning.isna().sum().to_string())
    print("\nMissing values after cleaning")
    print(prepared_dataset.isna().sum().to_string())

    print("\nExact duplicate counts")
    print(duplicate_counts.to_string())

    print("\nClass distribution")
    print(prepared_dataset["label"].value_counts().sort_index().to_string())

    print("\nColumn names")
    print(prepared_dataset.columns.tolist())

    print("\nFive reproducible sample rows")
    sample_size = min(5, len(prepared_dataset))
    sample = prepared_dataset.sample(n=sample_size, random_state=RANDOM_SEED)
    print(sample.to_string(index=False, max_colwidth=100))


if __name__ == "__main__":
    main()
