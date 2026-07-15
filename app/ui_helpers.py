"""UI-independent formatting and metrics helpers for the Streamlit app."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.fake_news_detector.explanation import LocalExplanation, TermContribution


@dataclass(frozen=True)
class ModelSummary:
    """Portfolio-facing summary loaded from a corrected metrics report."""

    model: str
    dataset: str
    curated_rows: int
    validation_macro_f1: float
    test_macro_f1: float


@dataclass(frozen=True)
class ExplanationSection:
    """One non-empty class-direction section ready for UI rendering."""

    heading: str
    rows: list[dict[str, str]]


class MetricsReportError(RuntimeError):
    """Raised when corrected experiment metrics cannot be read or validated."""


def load_model_summary(metrics_path: Path | str) -> ModelSummary:
    """Load the deployed model summary from corrected experiment JSON."""
    report_path = Path(metrics_path)
    if not report_path.is_file():
        raise MetricsReportError(f"Metrics report does not exist: {report_path}")

    try:
        report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
        selected_model = str(report["selected_model"])
        curated_rows = int(report["curation"]["output_rows"])
        validation_macro_f1 = float(
            report["validation_results"][selected_model]["metrics"]["macro_avg"]["f1"]
        )
        test_macro_f1 = float(report["test_metrics"]["macro_avg"]["f1"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise MetricsReportError(f"Invalid corrected metrics report: {report_path}") from exc

    model_name = "LinearSVC" if selected_model == "linear_svc" else selected_model
    return ModelSummary(
        model=model_name,
        dataset="ISOT Fake News Dataset",
        curated_rows=curated_rows,
        validation_macro_f1=validation_macro_f1,
        test_macro_f1=test_macro_f1,
    )


def has_article_input(title: str, text: str) -> bool:
    """Return whether either submitted article field contains visible text."""
    return bool(title.strip() or text.strip())


def format_signed_score(score: float) -> str:
    """Format a decision or contribution score with an explicit sign."""
    return f"{score:+.4f}"


def format_contribution_rows(
    contributions: list[TermContribution],
) -> list[dict[str, str]]:
    """Format local contributions without changing their model-ranked order."""
    return [
        {
            "Term": contribution["term"],
            "Signed contribution": format_signed_score(
                contribution["contribution"],
            ),
        }
        for contribution in contributions
    ]


def build_explanation_sections(
    explanation: LocalExplanation,
) -> list[ExplanationSection]:
    """Return only explanation directions that contain known article terms."""
    sections: list[ExplanationSection] = []
    if explanation["top_fake_terms"]:
        sections.append(
            ExplanationSection(
                heading="Terms supporting Fake",
                rows=format_contribution_rows(explanation["top_fake_terms"]),
            )
        )
    if explanation["top_real_terms"]:
        sections.append(
            ExplanationSection(
                heading="Terms supporting Real",
                rows=format_contribution_rows(explanation["top_real_terms"]),
            )
        )
    return sections
