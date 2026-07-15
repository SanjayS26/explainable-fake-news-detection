"""Tests for loading and validating ISOT-style CSV files."""

from pathlib import Path

import pandas as pd
import pytest

from fake_news_detector.data_loader import (
    DatasetValidationError,
    load_news_dataset,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a small CSV fixture to a temporary test path."""
    pd.DataFrame(rows).to_csv(path, index=False)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """A path that is not a file should fail with a useful exception."""
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="does not exist or is not a file"):
        load_news_dataset(missing_path, missing_path)


def test_empty_file_raises_validation_error(tmp_path: Path) -> None:
    """An empty file should be rejected as an invalid dataset."""
    empty_path = tmp_path / "empty.csv"
    empty_path.touch()

    with pytest.raises(DatasetValidationError, match="Could not read dataset file"):
        load_news_dataset(empty_path, empty_path)


def test_missing_required_columns_raises_validation_error(tmp_path: Path) -> None:
    """A readable CSV without the complete ISOT schema should be rejected."""
    incomplete_path = tmp_path / "incomplete.csv"
    _write_csv(
        incomplete_path,
        [{"title": "Example", "text": "Body", "subject": "News"}],
    )

    with pytest.raises(DatasetValidationError, match="missing required columns: date"):
        load_news_dataset(incomplete_path, incomplete_path)


def test_load_news_dataset_prepares_expected_dataframe(tmp_path: Path) -> None:
    """The loader should label, deduplicate, clean, combine, and shuffle data."""
    fake_path = tmp_path / "Fake.csv"
    true_path = tmp_path / "True.csv"
    duplicate_fake_row = {
        "title": "Duplicate title",
        "text": "Duplicate body",
        "subject": "News",
        "date": "January 1, 2018",
    }
    _write_csv(
        fake_path,
        [
            duplicate_fake_row,
            duplicate_fake_row,
            {
                **duplicate_fake_row,
                "title": " Duplicate title ",
                "text": " Duplicate body ",
            },
            {
                "title": None,
                "text": "Text-only article",
                "subject": "News",
                "date": "January 2, 2018",
            },
        ],
    )
    _write_csv(
        true_path,
        [
            {
                "title": "Real title",
                "text": None,
                "subject": "politicsNews",
                "date": "January 3, 2018",
            }
        ],
    )

    first_result = load_news_dataset(fake_path, true_path)
    second_result = load_news_dataset(fake_path, true_path)

    pd.testing.assert_frame_equal(first_result, second_result)
    assert first_result.shape == (3, 7)
    assert first_result["label"].value_counts().to_dict() == {0: 2, 1: 1}
    assert set(first_result["source_dataset"]) == {"fake", "real"}
    assert first_result[["title", "text"]].isna().sum().sum() == 0
    assert set(first_result["content"]) == {
        "Duplicate title Duplicate body",
        "Text-only article",
        "Real title",
    }
