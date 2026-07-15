"""Tests for Streamlit-independent presentation helpers."""

import json
from pathlib import Path

import pytest

from app.ui_helpers import (
    MetricsReportError,
    build_explanation_sections,
    format_contribution_rows,
    format_signed_score,
    has_article_input,
    load_model_summary,
)
from src.fake_news_detector.explanation import LocalExplanation, TermContribution


def _write_metrics_report(path: Path) -> None:
    """Write the minimal corrected report schema used by the sidebar helper."""
    report = {
        "selected_model": "linear_svc",
        "curation": {"output_rows": 39_099},
        "validation_results": {
            "linear_svc": {
                "metrics": {"macro_avg": {"f1": 0.991579158648405}}
            }
        },
        "test_metrics": {"macro_avg": {"f1": 0.9912370438309523}},
    }
    path.write_text(json.dumps(report), encoding="utf-8")


def test_model_summary_comes_from_corrected_metrics(tmp_path: Path) -> None:
    """Sidebar metadata should be derived from the machine-readable report."""
    report_path = tmp_path / "metrics.json"
    _write_metrics_report(report_path)

    summary = load_model_summary(report_path)

    assert summary.model == "LinearSVC"
    assert summary.dataset == "ISOT Fake News Dataset"
    assert summary.curated_rows == 39_099
    assert f"{summary.validation_macro_f1:.4f}" == "0.9916"
    assert f"{summary.test_macro_f1:.4f}" == "0.9912"


def test_missing_metrics_report_is_rejected(tmp_path: Path) -> None:
    """A missing corrected report should produce a focused helper error."""
    with pytest.raises(MetricsReportError, match="does not exist"):
        load_model_summary(tmp_path / "missing.json")


def test_invalid_metrics_report_is_rejected(tmp_path: Path) -> None:
    """Malformed corrected JSON should produce a focused helper error."""
    report_path = tmp_path / "metrics.json"
    report_path.write_text("not-json", encoding="utf-8")

    with pytest.raises(MetricsReportError, match="Invalid corrected metrics"):
        load_model_summary(report_path)


@pytest.mark.parametrize(
    ("title", "text", "expected"),
    [
        ("", "", False),
        ("  ", "\n", False),
        ("Headline", "", True),
        ("", "Article body", True),
    ],
)
def test_article_input_detection(title: str, text: str, expected: bool) -> None:
    """Input validation should ignore whitespace while accepting either field."""
    assert has_article_input(title, text) is expected


@pytest.mark.parametrize(
    ("score", "formatted"),
    [(0.183256, "+0.1833"), (-0.177967, "-0.1780"), (0.0, "+0.0000")],
)
def test_signed_score_formatting(score: float, formatted: str) -> None:
    """Displayed scores should always make their direction explicit."""
    assert format_signed_score(score) == formatted


def test_contribution_rows_preserve_terms_signs_and_order() -> None:
    """Term rows should retain the model ranking and signed contribution."""
    contributions = [
        TermContribution(term="fabricated", contribution=-0.42),
        TermContribution(term="report", contribution=-0.1),
    ]

    assert format_contribution_rows(contributions) == [
        {"Term": "fabricated", "Signed contribution": "-0.4200"},
        {"Term": "report", "Signed contribution": "-0.1000"},
    ]


def test_empty_explanation_directions_are_not_returned() -> None:
    """The UI helper must suppress sections without known article terms."""
    explanation = LocalExplanation(
        top_fake_terms=[],
        top_real_terms=[TermContribution(term="verified", contribution=0.31)],
        disclaimer="Model explanation only.",
    )

    sections = build_explanation_sections(explanation)

    assert len(sections) == 1
    assert sections[0].heading == "Terms supporting Real"
    assert sections[0].rows == [
        {"Term": "verified", "Signed contribution": "+0.3100"}
    ]


def test_both_explanation_directions_are_formatted() -> None:
    """Known Fake and Real terms should produce two class-direction sections."""
    explanation = LocalExplanation(
        top_fake_terms=[TermContribution(term="hoax", contribution=-0.2)],
        top_real_terms=[TermContribution(term="official", contribution=0.1)],
        disclaimer="Model explanation only.",
    )

    sections = build_explanation_sections(explanation)

    assert [section.heading for section in sections] == [
        "Terms supporting Fake",
        "Terms supporting Real",
    ]
