"""Tests for leakage-safe text preprocessing and baseline predictions."""

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from fake_news_detector.modeling.baselines import build_baseline_pipelines
from fake_news_detector.modeling.splitting import (
    build_split_manifest,
    create_dataset_splits,
)
from fake_news_detector.modeling.train import select_best_model


@pytest.fixture
def labeled_text() -> tuple[pd.Series, pd.Series]:
    """Return a small, separable text dataset for pipeline tests."""
    fake_text = [
        f"fabricated conspiracy shocking claim number {index}"
        for index in range(12)
    ]
    real_text = [
        f"verified report official statement number {index}"
        for index in range(12)
    ]
    return pd.Series(fake_text + real_text), pd.Series([0] * 12 + [1] * 12)


def test_baseline_builders_return_complete_pipelines() -> None:
    """Every baseline must contain TF-IDF followed by its classifier."""
    pipelines = build_baseline_pipelines(max_features=1_000)

    assert set(pipelines) == {
        "logistic_regression",
        "multinomial_nb",
        "linear_svc",
    }
    for pipeline in pipelines.values():
        assert isinstance(pipeline, Pipeline)
        assert list(pipeline.named_steps) == ["tfidf", "classifier"]
        assert not hasattr(pipeline.named_steps["tfidf"], "vocabulary_")


@pytest.mark.parametrize(
    "model_name",
    ["logistic_regression", "multinomial_nb", "linear_svc"],
)
def test_each_pipeline_fits_and_predicts(
    model_name: str,
    labeled_text: tuple[pd.Series, pd.Series],
) -> None:
    """All candidates should fit raw text and return binary predictions."""
    texts, labels = labeled_text
    pipeline = build_baseline_pipelines(max_features=1_000)[model_name]

    pipeline.fit(texts, labels)
    predictions = pipeline.predict(texts)

    assert hasattr(pipeline.named_steps["tfidf"], "vocabulary_")
    assert len(predictions) == len(texts)
    assert set(predictions).issubset({0, 1})


def test_validation_only_token_is_not_learned_from_prediction_input(
    labeled_text: tuple[pd.Series, pd.Series],
) -> None:
    """TF-IDF vocabulary must be learned only during pipeline fitting."""
    texts, labels = labeled_text
    pipeline = build_baseline_pipelines(max_features=1_000)["logistic_regression"]
    pipeline.fit(texts, labels)

    vocabulary = pipeline.named_steps["tfidf"].vocabulary_
    prediction = pipeline.predict(pd.Series(["validationonlytoken official report"]))

    assert "validationonlytoken" not in vocabulary
    assert prediction.shape == (1,)


def test_fitted_pipeline_survives_joblib_round_trip(
    tmp_path: Path,
    labeled_text: tuple[pd.Series, pd.Series],
) -> None:
    """A saved pipeline should preserve preprocessing and predictions."""
    texts, labels = labeled_text
    pipeline = build_baseline_pipelines(max_features=1_000)["linear_svc"]
    pipeline.fit(texts, labels)
    expected_predictions = pipeline.predict(texts)
    artifact_path = tmp_path / "pipeline.joblib"

    joblib.dump(pipeline, artifact_path)
    loaded_pipeline = joblib.load(artifact_path)

    assert loaded_pipeline.predict(texts).tolist() == expected_predictions.tolist()


def test_stratified_splits_are_reproducible_and_disjoint() -> None:
    """The split helper should create stable 70/15/15 memberships."""
    rows = []
    for index in range(100):
        label = index % 2
        title = f"Article {index}"
        text = f"Unique body {index}"
        rows.append(
            {
                "title": title,
                "text": text,
                "subject": "test",
                "date": f"2020-01-{(index % 28) + 1:02d}",
                "content": f"{title} {text}",
                "label": label,
            }
        )
    dataframe = pd.DataFrame(rows)

    first_splits = create_dataset_splits(dataframe)
    second_splits = create_dataset_splits(dataframe)
    first_manifest = build_split_manifest(first_splits).sort_values("row_id")
    second_manifest = build_split_manifest(second_splits).sort_values("row_id")

    assert len(first_splits.train) == 70
    assert len(first_splits.validation) == 15
    assert len(first_splits.test) == 15
    assert first_manifest["row_id"].is_unique
    assert set(first_manifest["split"]) == {"train", "validation", "test"}
    pd.testing.assert_frame_equal(
        first_manifest.reset_index(drop=True),
        second_manifest.reset_index(drop=True),
    )


def test_optional_cleaner_remains_inside_pipeline() -> None:
    """Source cleaning must be serialized with TF-IDF and the classifier."""
    pipeline = build_baseline_pipelines(
        max_features=1_000,
        remove_boilerplate=True,
    )["linear_svc"]

    assert list(pipeline.named_steps) == [
        "source_boilerplate_cleaner",
        "tfidf",
        "classifier",
    ]
    cleaned_text = pipeline.named_steps["source_boilerplate_cleaner"].transform(
        ["LONDON (Reuters) - An official report was released."],
    )
    assert "Reuters" not in cleaned_text[0]
    assert cleaned_text[0] == "An official report was released."


def test_model_selection_uses_validation_metrics_only() -> None:
    """Selection should depend only on the supplied validation result mapping."""
    validation_results = {
        "model_a": {"metrics": {"f1": 0.80, "accuracy": 0.99}},
        "model_b": {"metrics": {"f1": 0.90, "accuracy": 0.91}},
    }

    assert select_best_model(validation_results) == "model_b"
