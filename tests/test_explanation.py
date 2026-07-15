"""Tests for article-local LinearSVC term explanations."""

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from fake_news_detector.explanation import explain_news
from fake_news_detector.modeling.baselines import build_baseline_pipelines


def _fit_explanation_pipeline(*, remove_boilerplate: bool) -> Pipeline:
    """Fit a small separable pipeline with the requested production structure."""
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
        remove_boilerplate=remove_boilerplate,
    )["linear_svc"]
    pipeline.fit(
        pd.Series(fake_articles + real_articles),
        pd.Series([0] * len(fake_articles) + [1] * len(real_articles)),
    )
    return pipeline


def test_fake_supporting_terms_are_negative_and_article_local() -> None:
    """Fake terms must have negative contributions and occur in the article."""
    pipeline = _fit_explanation_pipeline(remove_boilerplate=True)
    content = "Fabricated hoax conspiracy invented rumor"
    explanation = explain_news(pipeline, "Fabricated hoax", "conspiracy invented rumor")
    fake_terms = explanation["top_fake_terms"]

    assert fake_terms
    assert all(item["contribution"] < 0 for item in fake_terms)
    assert all(item["term"] in content.lower() for item in fake_terms)
    assert [abs(item["contribution"]) for item in fake_terms] == sorted(
        (abs(item["contribution"]) for item in fake_terms),
        reverse=True,
    )


def test_real_supporting_terms_are_positive_and_article_local() -> None:
    """Real terms must have positive contributions and occur in the article."""
    pipeline = _fit_explanation_pipeline(remove_boilerplate=True)
    content = "Verified official report evidence confirmed statement"
    explanation = explain_news(
        pipeline,
        "Verified official report",
        "evidence confirmed statement",
    )
    real_terms = explanation["top_real_terms"]

    assert real_terms
    assert all(item["contribution"] > 0 for item in real_terms)
    assert all(item["term"] in content.lower() for item in real_terms)
    assert [abs(item["contribution"]) for item in real_terms] == sorted(
        (abs(item["contribution"]) for item in real_terms),
        reverse=True,
    )


def test_optional_cleaner_is_applied_before_tfidf() -> None:
    """Reuters boilerplate should be removed by the serialized cleaner step."""
    pipeline = _fit_explanation_pipeline(remove_boilerplate=True)
    explanation = explain_news(
        pipeline,
        "",
        "LONDON (Reuters) - Fabricated hoax conspiracy invented rumor",
    )
    returned_terms = {
        item["term"]
        for direction in ("top_fake_terms", "top_real_terms")
        for item in explanation[direction]
    }

    assert "london" not in returned_terms
    assert "reuters" not in returned_terms
    assert returned_terms


def test_explanation_also_supports_pipeline_without_cleaner() -> None:
    """The explainer should work when TF-IDF is the first pipeline step."""
    pipeline = _fit_explanation_pipeline(remove_boilerplate=False)
    explanation = explain_news(pipeline, "Fabricated hoax", "invented rumor")

    assert explanation["top_fake_terms"]


def test_empty_and_no_feature_articles_are_handled() -> None:
    """Empty input is invalid, while unknown vocabulary returns empty term lists."""
    pipeline = _fit_explanation_pipeline(remove_boilerplate=True)

    with pytest.raises(ValueError, match="must be non-empty"):
        explain_news(pipeline, " ", "\n")

    explanation = explain_news(pipeline, "xylophonequasar", "nebulauniquetoken")
    assert explanation["top_fake_terms"] == []
    assert explanation["top_real_terms"] == []


def test_explanation_schema_and_disclaimer_are_stable() -> None:
    """Local explanation output must retain its documented nested schema."""
    pipeline = _fit_explanation_pipeline(remove_boilerplate=True)
    explanation = explain_news(pipeline, "Official report", "verified evidence")

    assert set(explanation) == {
        "top_fake_terms",
        "top_real_terms",
        "disclaimer",
    }
    assert "do not prove" in explanation["disclaimer"]
    for direction in ("top_fake_terms", "top_real_terms"):
        assert all(set(item) == {"term", "contribution"} for item in explanation[direction])


def test_term_contributions_reconstruct_linear_svc_score() -> None:
    """All local term effects plus the intercept must equal the SVC margin."""
    pipeline = _fit_explanation_pipeline(remove_boilerplate=True)
    content = "Verified official report evidence with fabricated rumor"
    explanation = explain_news(pipeline, "", content, top_n=1_000)
    contribution_sum = sum(
        item["contribution"]
        for direction in ("top_fake_terms", "top_real_terms")
        for item in explanation[direction]
    )
    intercept = float(pipeline.named_steps["classifier"].intercept_[0])
    decision_score = float(pipeline.decision_function([content])[0])

    assert contribution_sum + intercept == pytest.approx(decision_score)
