"""Create reproducible, stratified dataset splits and stable row IDs."""

from dataclasses import dataclass
from hashlib import sha256

import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import (
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from ..data_loader import REQUIRED_COLUMNS
from ..data.curation import NORMALIZED_CONTENT_COLUMN, ROW_ID_COLUMN


@dataclass(frozen=True)
class DatasetSplits:
    """Container for mutually exclusive train, validation, and test rows."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def _stable_row_ids(dataframe: pd.DataFrame) -> pd.Series:
    """Hash immutable source fields into deterministic, content-free row IDs."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        missing_names = ", ".join(missing_columns)
        raise ValueError(f"Cannot create row IDs; missing columns: {missing_names}")

    canonical_rows = (
        dataframe.loc[:, list(REQUIRED_COLUMNS)]
        .fillna("")
        .astype(str)
        .agg("\x1f".join, axis=1)
    )
    return canonical_rows.map(
        lambda value: sha256(value.encode("utf-8")).hexdigest()
    ).rename("row_id")


def create_dataset_splits(
    dataframe: pd.DataFrame,
    *,
    random_state: int = RANDOM_SEED,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
) -> DatasetSplits:
    """Return stratified 70/15/15 splits with stable, non-overlapping row IDs."""
    required_model_columns = {"content", "label"}
    missing_columns = sorted(required_model_columns - set(dataframe.columns))
    if missing_columns:
        missing_names = ", ".join(missing_columns)
        raise ValueError(f"Cannot split dataset; missing columns: {missing_names}")

    ratio_total = train_ratio + validation_ratio + test_ratio
    if not all(ratio > 0 for ratio in (train_ratio, validation_ratio, test_ratio)):
        raise ValueError("All split ratios must be positive.")
    if abs(ratio_total - 1.0) > 1e-9:
        raise ValueError("Train, validation, and test ratios must sum to 1.0.")

    data_with_ids = dataframe.copy()
    data_with_ids["row_id"] = _stable_row_ids(data_with_ids)
    if not data_with_ids["row_id"].is_unique:
        raise ValueError("Stable row IDs are not unique; exact duplicates remain.")

    holdout_ratio = validation_ratio + test_ratio
    train_rows, holdout_rows = train_test_split(
        data_with_ids,
        test_size=holdout_ratio,
        stratify=data_with_ids["label"],
        random_state=random_state,
    )
    test_fraction_of_holdout = test_ratio / holdout_ratio
    validation_rows, test_rows = train_test_split(
        holdout_rows,
        test_size=test_fraction_of_holdout,
        stratify=holdout_rows["label"],
        random_state=random_state,
    )

    splits = DatasetSplits(
        train=train_rows.reset_index(drop=True),
        validation=validation_rows.reset_index(drop=True),
        test=test_rows.reset_index(drop=True),
    )
    _validate_split_membership(splits, expected_rows=len(dataframe))
    return splits


def _validate_split_membership(splits: DatasetSplits, *, expected_rows: int) -> None:
    """Ensure every row belongs to exactly one split."""
    split_id_sets = [
        set(splits.train["row_id"]),
        set(splits.validation["row_id"]),
        set(splits.test["row_id"]),
    ]
    if any(
        left_ids & right_ids
        for index, left_ids in enumerate(split_id_sets)
        for right_ids in split_id_sets[index + 1 :]
    ):
        raise ValueError("Dataset splits contain overlapping row IDs.")
    if sum(len(row_ids) for row_ids in split_id_sets) != expected_rows:
        raise ValueError("Dataset splits do not contain every input row exactly once.")


def build_split_manifest(splits: DatasetSplits) -> pd.DataFrame:
    """Return a content-free manifest mapping stable row IDs to split names."""
    return pd.concat(
        [
            split_rows.loc[:, ["row_id"]].assign(split=split_name)
            for split_name, split_rows in (
                ("train", splits.train),
                ("validation", splits.validation),
                ("test", splits.test),
            )
        ],
        ignore_index=True,
    )


def validate_normalized_content_is_disjoint(splits: DatasetSplits) -> None:
    """Raise if normalized model content appears in more than one split."""
    split_content_sets = {
        "train": set(splits.train[NORMALIZED_CONTENT_COLUMN]),
        "validation": set(splits.validation[NORMALIZED_CONTENT_COLUMN]),
        "test": set(splits.test[NORMALIZED_CONTENT_COLUMN]),
    }
    for left_name, right_name in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = split_content_sets[left_name] & split_content_sets[right_name]
        if overlap:
            raise ValueError(
                "Normalized content overlaps between "
                f"{left_name} and {right_name}: {len(overlap)} groups."
            )


def create_content_safe_splits(
    dataframe: pd.DataFrame,
    *,
    random_state: int = RANDOM_SEED,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
) -> DatasetSplits:
    """Split a normalized-content curated dataset with overlap safeguards."""
    required_columns = {
        "content",
        "label",
        ROW_ID_COLUMN,
        NORMALIZED_CONTENT_COLUMN,
    }
    missing_columns = sorted(required_columns - set(dataframe.columns))
    if missing_columns:
        missing_names = ", ".join(missing_columns)
        raise ValueError(f"Cannot create content-safe splits; missing: {missing_names}")
    if not dataframe[ROW_ID_COLUMN].is_unique:
        raise ValueError("Content-safe splitting requires unique row IDs.")
    if not dataframe[NORMALIZED_CONTENT_COLUMN].is_unique:
        raise ValueError("Content-safe splitting requires unique normalized content.")

    ratio_total = train_ratio + validation_ratio + test_ratio
    if not all(ratio > 0 for ratio in (train_ratio, validation_ratio, test_ratio)):
        raise ValueError("All split ratios must be positive.")
    if abs(ratio_total - 1.0) > 1e-9:
        raise ValueError("Train, validation, and test ratios must sum to 1.0.")

    holdout_ratio = validation_ratio + test_ratio
    train_rows, holdout_rows = train_test_split(
        dataframe,
        test_size=holdout_ratio,
        stratify=dataframe["label"],
        random_state=random_state,
    )
    validation_rows, test_rows = train_test_split(
        holdout_rows,
        test_size=test_ratio / holdout_ratio,
        stratify=holdout_rows["label"],
        random_state=random_state,
    )
    splits = DatasetSplits(
        train=train_rows.reset_index(drop=True),
        validation=validation_rows.reset_index(drop=True),
        test=test_rows.reset_index(drop=True),
    )
    _validate_split_membership(splits, expected_rows=len(dataframe))
    validate_normalized_content_is_disjoint(splits)
    return splits
