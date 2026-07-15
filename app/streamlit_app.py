"""Streamlit interface for the corrected production fake-news classifier."""

import logging
import sys
from pathlib import Path

import streamlit as st
from sklearn.pipeline import Pipeline

# ``streamlit run app/streamlit_app.py`` places ``app/`` on ``sys.path`` but may
# omit the repository root. Resolve it from this file so local packages import
# consistently from the CLI, Streamlit tests, and IDE execution.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (  # noqa: E402
    MetricsReportError,
    build_explanation_sections,
    format_signed_score,
    has_article_input,
    load_model_summary,
)
from src.fake_news_detector.config import (  # noqa: E402
    DEDUPLICATED_CLEANED_METRICS_PATH,
)
from src.fake_news_detector.explanation import ExplanationError  # noqa: E402
from src.fake_news_detector.prediction import (  # noqa: E402
    ModelLoadError,
    PredictionResult,
    load_prediction_pipeline,
    predict_news_with_pipeline,
)


LOGGER = logging.getLogger(__name__)
TITLE_KEY = "news_title"
BODY_KEY = "article_body"
RESULT_KEY = "prediction_result"


@st.cache_resource(show_spinner=False)
def get_prediction_pipeline() -> Pipeline:
    """Load and cache the trusted production pipeline for this app process."""
    return load_prediction_pipeline()


def clear_application_state() -> None:
    """Clear submitted inputs and any previously displayed prediction."""
    st.session_state[TITLE_KEY] = ""
    st.session_state[BODY_KEY] = ""
    st.session_state.pop(RESULT_KEY, None)


def render_sidebar() -> None:
    """Render corrected experiment metadata from its machine-readable report."""
    st.sidebar.header("Model details")
    try:
        summary = load_model_summary(DEDUPLICATED_CLEANED_METRICS_PATH)
    except MetricsReportError:
        LOGGER.exception("Could not load corrected metrics")
        st.sidebar.error("Corrected model metrics are unavailable.")
        return

    st.sidebar.markdown(f"**Model:** {summary.model}")
    st.sidebar.markdown(f"**Dataset:** {summary.dataset}")
    st.sidebar.metric("Curated rows", f"{summary.curated_rows:,}")
    st.sidebar.metric(
        "Validation macro F1",
        f"{summary.validation_macro_f1:.4f}",
    )
    st.sidebar.metric("Test macro F1", f"{summary.test_macro_f1:.4f}")


def render_prediction(result: PredictionResult) -> None:
    """Render prediction fields and any non-empty local explanations."""
    st.subheader("Analysis result")
    prediction_column, score_column, strength_column = st.columns(3)
    prediction_column.metric("Prediction", result["prediction"])
    score_column.metric(
        "Decision score",
        format_signed_score(result["decision_score"]),
    )
    strength_column.metric("Decision strength", result["decision_strength"])
    st.caption(
        "The LinearSVC decision score is a signed distance from its decision "
        "boundary. It is not a probability or confidence percentage."
    )

    explanation = result["explanation"]
    sections = build_explanation_sections(explanation)
    if sections:
        st.subheader("Local model explanation")
        for section in sections:
            st.markdown(f"#### {section.heading}")
            st.dataframe(section.rows, hide_index=True, width="stretch")
        st.caption(explanation["disclaimer"])
    else:
        st.info("No known TF-IDF terms remained after preprocessing.")


def render_model_notes() -> None:
    """Render concise audit findings and deployment limitations."""
    with st.expander("Model Audit"):
        st.markdown(
            """
- The original random-row split contained duplicate-content leakage.
- More than 5,500 duplicate rows were removed before the corrected split.
- Obvious source-identifying boilerplate was cleaned inside the saved pipeline.
- Normalized-content overlap across train, validation, and test is zero.
"""
        )

    with st.expander("Limitations"):
        st.markdown(
            """
- This is dataset classification, not genuine fact verification.
- Publisher vocabulary, writing style, topic, and collection-period artifacts
  can influence predictions.
- A prediction is a model output and should never be treated as proof that an
  article or claim is factually true or false.
"""
        )


def main() -> None:
    """Render and run the Streamlit application."""
    st.set_page_config(
        page_title="Explainable Fake News Detector",
        page_icon="📰",
        layout="centered",
    )
    render_sidebar()

    st.title("Explainable Fake News Detector")
    st.write(
        "Analyse an article using the corrected, content-deduplicated "
        "TF-IDF and LinearSVC pipeline."
    )

    title = st.text_input("News title", key=TITLE_KEY)
    body = st.text_area(
        "Article body",
        key=BODY_KEY,
        height=240,
        placeholder="Paste the full article text here...",
    )

    analyse_column, clear_column = st.columns(2)
    analyse_clicked = analyse_column.button(
        "Analyse Article",
        type="primary",
        width="stretch",
    )
    clear_column.button(
        "Clear",
        width="stretch",
        on_click=clear_application_state,
    )

    if analyse_clicked:
        if not has_article_input(title, body):
            st.warning("Enter a news title, an article body, or both.")
            st.session_state.pop(RESULT_KEY, None)
        else:
            st.session_state.pop(RESULT_KEY, None)
            try:
                with st.spinner("Analysing article..."):
                    pipeline = get_prediction_pipeline()
                    st.session_state[RESULT_KEY] = predict_news_with_pipeline(
                        title,
                        body,
                        pipeline,
                    )
            except ModelLoadError:
                LOGGER.exception("Production model could not be loaded")
                st.error(
                    "The production model is missing, invalid, or unfitted. "
                    "Restore the corrected joblib artifact and try again."
                )
            except (ExplanationError, ValueError) as exc:
                LOGGER.exception("Prediction input or explanation failed")
                st.error(str(exc))
            except Exception:
                LOGGER.exception("Unexpected prediction failure")
                st.error(
                    "An unexpected prediction error occurred. Check the application "
                    "logs and model artifact."
                )

    saved_result = st.session_state.get(RESULT_KEY)
    if saved_result is not None:
        render_prediction(saved_result)

    render_model_notes()


if __name__ == "__main__":
    main()
