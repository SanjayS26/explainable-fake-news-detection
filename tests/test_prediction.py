"""Tests for production fake-news prediction."""

from collections.abc import Iterator
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from fake_news_detector.data_loader import combine_title_and_text
from fake_news_detector.modeling.baselines import build_baseline_pipelines
from fake_news_detector.prediction import (
    ModelLoadError,
    clear_model_cache,
    describe_decision_strength,
    load_prediction_pipeline,
    predict_news,
)


@pytest.fixture
def prediction_model_path(tmp_path: Path) -> Iterator[Path]:
    """Create a fitted cleaned LinearSVC pipeline for isolated inference tests."""
    fake_articles = [
        f"fabricated hoax conspiracy invented rumor item {index}"
        for index in range(12)
    ]
    real_articles = [
        f"verified official report evidence confirmed statement item {index}"
        for index in range(12)
    ]
    pipeline = build_baseline_pipelines(
        max_features=1_000,
        remove_boilerplate=True,
    )["linear_svc"]
    pipeline.fit(
        pd.Series(fake_articles + real_articles),
        pd.Series([0] * len(fake_articles) + [1] * len(real_articles)),
    )
    model_path = tmp_path / "prediction_pipeline.joblib"
    joblib.dump(pipeline, model_path)
    clear_model_cache()
    yield model_path
    clear_model_cache()


def test_empty_title_and_text_are_rejected() -> None:
    """Whitespace-only title and body must not reach the model."""
    with pytest.raises(ValueError, match="must be non-empty"):
        predict_news("  ", "\n\t")


def test_valid_fake_prediction(prediction_model_path: Path) -> None:
    """A clearly fake fixture article should return label zero and Fake."""
    result = predict_news(
        "Fabricated hoax",
        "conspiracy invented rumor",
        model_path=prediction_model_path,
    )

    assert result["numeric_label"] == 0
    assert result["prediction"] == "Fake"
    assert result["decision_score"] < 0


def test_valid_real_prediction(prediction_model_path: Path) -> None:
    """A clearly real fixture article should return label one and Real."""
    result = predict_news(
        "Verified official report",
        "evidence confirmed statement",
        model_path=prediction_model_path,
    )

    assert result["numeric_label"] == 1
    assert result["prediction"] == "Real"
    assert result["decision_score"] > 0


def test_model_loading_is_validated_and_cached(
    prediction_model_path: Path,
) -> None:
    """Repeated loading should return one validated complete Pipeline instance."""
    first_model = load_prediction_pipeline(prediction_model_path)
    second_model = load_prediction_pipeline(str(prediction_model_path))

    assert first_model is second_model
    assert isinstance(first_model, Pipeline)
    assert list(first_model.named_steps) == [
        "source_boilerplate_cleaner",
        "tfidf",
        "classifier",
    ]


def test_model_loading_accepts_optional_cleaner(tmp_path: Path) -> None:
    """A fitted TF-IDF and LinearSVC pipeline may omit the optional cleaner."""
    texts = pd.Series(["fake hoax"] * 4 + ["real verified"] * 4)
    labels = pd.Series([0] * 4 + [1] * 4)
    pipeline = build_baseline_pipelines(max_features=100)["linear_svc"]
    pipeline.fit(texts, labels)
    artifact_path = tmp_path / "pipeline_without_cleaner.joblib"
    joblib.dump(pipeline, artifact_path)

    loaded_pipeline = load_prediction_pipeline(artifact_path)

    assert list(loaded_pipeline.named_steps) == ["tfidf", "classifier"]


def test_prediction_output_schema(prediction_model_path: Path) -> None:
    """Prediction results must expose the documented JSON-compatible fields."""
    result = predict_news(
        "Official update",
        "verified report with evidence",
        model_path=prediction_model_path,
    )

    assert set(result) == {
        "numeric_label",
        "prediction",
        "decision_score",
        "decision_strength",
        "explanation",
    }
    assert isinstance(result["numeric_label"], int)
    assert result["prediction"] in {"Fake", "Real"}
    assert isinstance(result["decision_score"], float)
    assert result["decision_strength"] in {"Weak", "Moderate", "Strong"}
    assert set(result["explanation"]) == {
        "top_fake_terms",
        "top_real_terms",
        "disclaimer",
    }


def test_title_and_text_use_training_combination() -> None:
    """Inference content must use the shared stripped single-space join."""
    assert combine_title_and_text("  Headline  ", "  Article body  ") == (
        "Headline Article body"
    )
    assert combine_title_and_text("Headline", "") == "Headline"
    assert combine_title_and_text("", "Article body") == "Article body"


@pytest.mark.parametrize(
    ("score", "expected_strength"),
    [
        (0.10, "Weak"),
        (-0.49, "Weak"),
        (0.50, "Moderate"),
        (-1.49, "Moderate"),
        (1.50, "Strong"),
        (-2.00, "Strong"),
    ],
)
def test_decision_strength_uses_absolute_margin(
    score: float,
    expected_strength: str,
) -> None:
    """Strength should describe margin size independently of predicted class."""
    assert describe_decision_strength(score) == expected_strength


def test_model_loading_rejects_missing_artifact(tmp_path: Path) -> None:
    """A missing joblib artifact should produce a clear model-loading error."""
    with pytest.raises(ModelLoadError, match="does not exist"):
        load_prediction_pipeline(tmp_path / "missing.joblib")


def test_model_loading_rejects_non_svc_pipeline(tmp_path: Path) -> None:
    """A fitted pipeline without the production LinearSVC must be rejected."""
    texts = pd.Series(["fake hoax"] * 4 + ["real verified"] * 4)
    labels = pd.Series([0] * 4 + [1] * 4)
    wrong_model = build_baseline_pipelines(max_features=100)["logistic_regression"]
    wrong_model.fit(texts, labels)
    artifact_path = tmp_path / "wrong_model.joblib"
    joblib.dump(wrong_model, artifact_path)

    with pytest.raises(ModelLoadError, match="no fitted LinearSVC"):
        load_prediction_pipeline(artifact_path)
