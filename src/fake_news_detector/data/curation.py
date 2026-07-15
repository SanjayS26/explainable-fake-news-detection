"""Curate unique normalized-content groups before dataset splitting."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import pandas as pd


NORMALIZED_CONTENT_COLUMN: str = "normalized_content"
ROW_ID_COLUMN: str = "row_id"
WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class ContentCurationResult:
    """Hold a curated dataframe and machine-readable removal statistics."""

    dataframe: pd.DataFrame
    summary: dict[str, Any]


def normalize_content(text: str) -> str:
    """Create a stable case-folded, Unicode-normalized content representation."""
    unicode_normalized = unicodedata.normalize("NFKC", str(text))
    return WHITESPACE.sub(" ", unicode_normalized).strip().casefold()


def _content_row_id(normalized_content: str) -> str:
    """Hash normalized model content into a stable row identifier."""
    return sha256(normalized_content.encode("utf-8")).hexdigest()


def curate_normalized_content(
    dataframe: pd.DataFrame,
    *,
    content_transform: Callable[[str], str] | None = None,
    normalization_name: str = "normalized_original_content",
) -> ContentCurationResult:
    """Remove empty, conflicting-label, and same-label normalized duplicates.

    The optional transform is used only to define curation groups and stable IDs.
    Model preprocessing remains inside its sklearn Pipeline.
    """
    missing_columns = sorted({"content", "label"} - set(dataframe.columns))
    if missing_columns:
        missing_names = ", ".join(missing_columns)
        raise ValueError(f"Cannot curate content; missing columns: {missing_names}")

    curated = dataframe.copy()
    grouping_content = curated["content"].astype(str)
    if content_transform is not None:
        grouping_content = grouping_content.map(content_transform)
    curated[NORMALIZED_CONTENT_COLUMN] = grouping_content.map(normalize_content)

    input_rows = int(len(curated))
    empty_mask = curated[NORMALIZED_CONTENT_COLUMN].eq("")
    empty_rows_removed = int(empty_mask.sum())
    curated = curated.loc[~empty_mask].copy()

    label_counts = curated.groupby(NORMALIZED_CONTENT_COLUMN)["label"].nunique()
    conflicting_groups = set(label_counts.loc[label_counts > 1].index)
    conflicting_mask = curated[NORMALIZED_CONTENT_COLUMN].isin(conflicting_groups)
    conflicting_rows_removed = int(conflicting_mask.sum())
    curated = curated.loc[~conflicting_mask].copy()

    group_sizes = curated.groupby(NORMALIZED_CONTENT_COLUMN).size()
    duplicate_group_sizes = group_sizes.loc[group_sizes > 1]
    same_label_duplicate_groups = int(len(duplicate_group_sizes))
    same_label_duplicate_rows_removed = int((duplicate_group_sizes - 1).sum())

    curated = (
        curated.sort_values(
            [NORMALIZED_CONTENT_COLUMN, "content", "label"],
            kind="mergesort",
        )
        .drop_duplicates(NORMALIZED_CONTENT_COLUMN, keep="first")
        .copy()
    )
    curated[ROW_ID_COLUMN] = curated[NORMALIZED_CONTENT_COLUMN].map(_content_row_id)
    curated = curated.reset_index(drop=True)

    if not curated[ROW_ID_COLUMN].is_unique:
        raise ValueError("Content-based row IDs are not unique after curation.")
    if not curated[NORMALIZED_CONTENT_COLUMN].is_unique:
        raise ValueError("Normalized content remains duplicated after curation.")

    summary: dict[str, Any] = {
        "normalization": normalization_name,
        "input_rows": input_rows,
        "empty_content_rows_removed": empty_rows_removed,
        "conflicting_label_groups_removed": int(len(conflicting_groups)),
        "conflicting_label_rows_removed": conflicting_rows_removed,
        "same_label_duplicate_groups": same_label_duplicate_groups,
        "same_label_duplicate_rows_removed": same_label_duplicate_rows_removed,
        "output_rows": int(len(curated)),
    }
    return ContentCurationResult(dataframe=curated, summary=summary)
