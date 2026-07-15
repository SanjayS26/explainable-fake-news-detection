"""Tests for normalized-content curation and corrected experiment safeguards."""

import pandas as pd
import pytest

from fake_news_detector.data.curation import (
    NORMALIZED_CONTENT_COLUMN,
    ROW_ID_COLUMN,
    curate_normalized_content,
    normalize_content,
)
from fake_news_detector.evaluation.audit import extract_top_features
from fake_news_detector.evaluation.metrics import calculate_detailed_metrics
from fake_news_detector.features.text import remove_source_boilerplate
from fake_news_detector.modeling.baselines import build_baseline_pipelines
from fake_news_detector.modeling.corrected_experiment import (
    select_best_model_by_macro_f1,
)
from fake_news_detector.modeling.splitting import (
    DatasetSplits,
    create_content_safe_splits,
    validate_normalized_content_is_disjoint,
)


def test_normalize_content_is_unicode_case_and_whitespace_stable() -> None:
    """Equivalent text forms should produce the same normalized content."""
    first = normalize_content("  Café\nNEWS  ")
    second = normalize_content("cafe\u0301 news")

    assert first == second == "café news"


def test_curation_removes_conflicts_duplicates_and_empty_content() -> None:
    """Curation should keep one same-label row and remove conflict groups."""
    dataframe = pd.DataFrame(
        {
            "content": [
                "Same ARTICLE",
                " same   article ",
                "Conflict",
                " conflict ",
                "Unique real article",
                "   ",
            ],
            "label": [0, 0, 0, 1, 1, 0],
        }
    )

    result = curate_normalized_content(dataframe)

    assert set(result.dataframe[NORMALIZED_CONTENT_COLUMN]) == {
        "same article",
        "unique real article",
    }
    assert result.dataframe[ROW_ID_COLUMN].is_unique
    assert result.summary == {
        "normalization": "normalized_original_content",
        "input_rows": 6,
        "empty_content_rows_removed": 1,
        "conflicting_label_groups_removed": 1,
        "conflicting_label_rows_removed": 2,
        "same_label_duplicate_groups": 1,
        "same_label_duplicate_rows_removed": 1,
        "output_rows": 2,
    }


def test_content_ids_are_stable_when_input_order_changes() -> None:
    """Content hashes and canonical rows should not depend on source row order."""
    dataframe = pd.DataFrame(
        {
            "content": ["Beta article", "Alpha article", " beta article "],
            "label": [1, 0, 1],
        }
    )
    shuffled = dataframe.sample(frac=1, random_state=42).reset_index(drop=True)

    first = curate_normalized_content(dataframe).dataframe
    second = curate_normalized_content(shuffled).dataframe

    pd.testing.assert_frame_equal(
        first.sort_values(ROW_ID_COLUMN).reset_index(drop=True),
        second.sort_values(ROW_ID_COLUMN).reset_index(drop=True),
    )


def test_cleaned_curation_detects_cleaning_created_duplicates() -> None:
    """Boilerplate removal should participate in deduplication for that variant."""
    dataframe = pd.DataFrame(
        {
            "content": [
                "LONDON (Reuters) - The report was released.",
                "The report was released.",
            ],
            "label": [1, 1],
        }
    )

    original = curate_normalized_content(dataframe)
    cleaned = curate_normalized_content(
        dataframe,
        content_transform=remove_source_boilerplate,
    )

    assert len(original.dataframe) == 2
    assert len(cleaned.dataframe) == 1
    assert cleaned.summary["same_label_duplicate_rows_removed"] == 1


def test_content_safe_splits_are_stratified_and_disjoint() -> None:
    """Corrected splits should preserve 70/15/15 and have no content overlap."""
    dataframe = pd.DataFrame(
        {
            "content": [f"Unique article {index}" for index in range(100)],
            "label": [index % 2 for index in range(100)],
        }
    )
    curated = curate_normalized_content(dataframe).dataframe

    splits = create_content_safe_splits(curated)

    assert (len(splits.train), len(splits.validation), len(splits.test)) == (70, 15, 15)
    validate_normalized_content_is_disjoint(splits)
    assert not (
        set(splits.train[NORMALIZED_CONTENT_COLUMN])
        & set(splits.validation[NORMALIZED_CONTENT_COLUMN])
    )


def test_overlap_validator_rejects_normalized_content_leakage() -> None:
    """A repeated normalized-content group across splits must fail loudly."""
    train = pd.DataFrame({NORMALIZED_CONTENT_COLUMN: ["shared"], "row_id": ["a"]})
    validation = pd.DataFrame(
        {NORMALIZED_CONTENT_COLUMN: ["shared"], "row_id": ["b"]}
    )
    test = pd.DataFrame({NORMALIZED_CONTENT_COLUMN: ["unique"], "row_id": ["c"]})

    with pytest.raises(ValueError, match="overlaps between train and validation"):
        validate_normalized_content_is_disjoint(
            DatasetSplits(train=train, validation=validation, test=test)
        )


def test_detailed_metrics_include_every_required_average() -> None:
    """Corrected reports should include class, macro, and weighted metrics."""
    metrics = calculate_detailed_metrics([0, 0, 1, 1], [0, 1, 1, 1])

    assert set(metrics["per_class"]) == {"fake", "real"}
    assert set(metrics["macro_avg"]) == {"precision", "recall", "f1", "support"}
    assert set(metrics["weighted_avg"]) == {
        "precision",
        "recall",
        "f1",
        "support",
    }
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]


def test_corrected_selection_uses_macro_f1() -> None:
    """Higher accuracy must not override a better validation macro F1."""
    validation_results = {
        "higher_accuracy": {
            "metrics": {"accuracy": 0.99, "macro_avg": {"f1": 0.80}}
        },
        "higher_macro_f1": {
            "metrics": {"accuracy": 0.95, "macro_avg": {"f1": 0.90}}
        },
    }

    assert select_best_model_by_macro_f1(validation_results) == "higher_macro_f1"


def test_feature_report_supports_multinomial_nb() -> None:
    """Feature reports should work even if MultinomialNB wins selection."""
    texts = pd.Series(
        ["fabricated shocking claim"] * 6 + ["verified official report"] * 6
    )
    labels = pd.Series([0] * 6 + [1] * 6)
    pipeline = build_baseline_pipelines(max_features=100)["multinomial_nb"]
    pipeline.fit(texts, labels)

    features = extract_top_features(
        pipeline,
        model_name="multinomial_nb",
        top_n=3,
    )

    assert len(features) == 6
    assert set(features["predicted_class"]) == {"Fake", "Real"}
