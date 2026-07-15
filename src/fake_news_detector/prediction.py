"""Production inference for the corrected fake-news text pipeline.

Joblib files can execute Python code while loading. Only load model artifacts
created by this project and never accept an untrusted joblib file.
"""

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import TypedDict, cast

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import PREDICTION_PIPELINE_PATH
from .data_loader import combine_title_and_text
from .explanation import DEFAULT_TOP_TERMS, LocalExplanation, explain_content
from .features.text import SourceBoilerplateCleaner


LOGGER = logging.getLogger(__name__)

WEAK_SCORE_LIMIT: float = 0.5
STRONG_SCORE_LIMIT: float = 1.5
SUPPORTED_PIPELINE_STEPS: tuple[tuple[str, ...], ...] = (
    ("tfidf", "classifier"),
    ("source_boilerplate_cleaner", "tfidf", "classifier"),
)


class PredictionResult(TypedDict):
    """JSON-compatible schema returned for one prediction."""

    numeric_label: int
    prediction: str
    decision_score: float
    decision_strength: str
    explanation: LocalExplanation


class ModelLoadError(RuntimeError):
    """Raised when the production model cannot be loaded or validated."""


def _validate_pipeline(model: object, model_path: Path) -> Pipeline:
    """Validate the expected fitted preprocessing and classifier pipeline."""
    if not isinstance(model, Pipeline):
        raise ModelLoadError(f"Model artifact is not an sklearn Pipeline: {model_path}")

    step_names = tuple(model.named_steps)
    if step_names not in SUPPORTED_PIPELINE_STEPS:
        raise ModelLoadError(
            "Production pipeline must contain TF-IDF and classification, with "
            f"optional boilerplate cleaning first; found {step_names}"
        )

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    if "source_boilerplate_cleaner" in model.named_steps:
        cleaner = model.named_steps["source_boilerplate_cleaner"]
        is_expected_cleaner = isinstance(cleaner, SourceBoilerplateCleaner) or (
            type(cleaner).__name__ == "SourceBoilerplateCleaner"
            and callable(getattr(cleaner, "transform", None))
        )
        if not is_expected_cleaner:
            raise ModelLoadError("Production pipeline has an unexpected cleaning step.")
    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(
        vectorizer,
        "vocabulary_",
    ):
        raise ModelLoadError("Production pipeline has no fitted TF-IDF vectorizer.")
    if not isinstance(classifier, LinearSVC) or not hasattr(classifier, "classes_"):
        raise ModelLoadError("Production pipeline has no fitted LinearSVC classifier.")
    if set(int(label) for label in classifier.classes_) != {0, 1}:
        raise ModelLoadError("Production classifier must use binary labels 0 and 1.")
    return model


@lru_cache(maxsize=2)
def _load_cached_pipeline(model_path: Path) -> Pipeline:
    """Load and validate a trusted local joblib pipeline once per resolved path."""
    if model_path.suffix.lower() != ".joblib":
        raise ModelLoadError(f"Model artifact must be a .joblib file: {model_path}")
    if not model_path.is_file():
        raise ModelLoadError(f"Model artifact does not exist: {model_path}")

    try:
        loaded_model = joblib.load(model_path)
    except Exception as exc:
        raise ModelLoadError(f"Could not load model artifact: {model_path}") from exc

    pipeline = _validate_pipeline(loaded_model, model_path)
    LOGGER.info("Loaded production prediction pipeline from %s", model_path)
    return pipeline


def load_prediction_pipeline(
    model_path: Path | str = PREDICTION_PIPELINE_PATH,
) -> Pipeline:
    """Return the cached, validated production prediction pipeline."""
    resolved_path = Path(model_path).resolve()
    return _load_cached_pipeline(resolved_path)


def clear_model_cache() -> None:
    """Clear the model cache, primarily for tests or artifact replacement."""
    _load_cached_pipeline.cache_clear()


def describe_decision_strength(decision_score: float) -> str:
    """Describe distance from the LinearSVC boundary without implying probability."""
    absolute_score = abs(decision_score)
    if absolute_score < WEAK_SCORE_LIMIT:
        return "Weak"
    if absolute_score < STRONG_SCORE_LIMIT:
        return "Moderate"
    return "Strong"


def predict_news(
    title: str,
    text: str,
    *,
    model_path: Path | str = PREDICTION_PIPELINE_PATH,
    top_terms: int = DEFAULT_TOP_TERMS,
) -> PredictionResult:
    """Classify one title/body pair using the complete saved pipeline.

    The LinearSVC decision score is a signed distance from its decision
    boundary. It is not a probability or calibrated confidence percentage.
    """
    content = combine_title_and_text(title, text)
    if not content:
        raise ValueError("At least one of title or article text must be non-empty.")

    pipeline = load_prediction_pipeline(model_path)
    return _predict_combined_content(
        content,
        pipeline,
        top_terms=top_terms,
    )


def predict_news_with_pipeline(
    title: str,
    text: str,
    pipeline: Pipeline,
    *,
    top_terms: int = DEFAULT_TOP_TERMS,
) -> PredictionResult:
    """Classify one article with an already loaded, complete sklearn Pipeline."""
    content = combine_title_and_text(title, text)
    if not content:
        raise ValueError("At least one of title or article text must be non-empty.")

    return _predict_combined_content(content, pipeline, top_terms=top_terms)


def _predict_combined_content(
    content: str,
    pipeline: Pipeline,
    *,
    top_terms: int,
) -> PredictionResult:
    """Predict and explain content that has already passed input validation."""

    numeric_label = int(pipeline.predict([content])[0])
    if numeric_label not in {0, 1}:
        raise RuntimeError(f"Pipeline returned an unsupported label: {numeric_label}")

    raw_scores = cast(np.ndarray, pipeline.decision_function([content]))
    decision_score = float(np.asarray(raw_scores).reshape(-1)[0])
    return {
        "numeric_label": numeric_label,
        "prediction": "Real" if numeric_label == 1 else "Fake",
        "decision_score": decision_score,
        "decision_strength": describe_decision_strength(decision_score),
        "explanation": explain_content(pipeline, content, top_n=top_terms),
    }


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for one-off prediction checks."""
    parser = argparse.ArgumentParser(
        description="Classify a news title and article body with the saved pipeline.",
    )
    parser.add_argument("--title", default="", help="News article title.")
    parser.add_argument("--text", default="", help="News article body.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PREDICTION_PIPELINE_PATH,
        help="Trusted local corrected pipeline artifact.",
    )
    parser.add_argument(
        "--top-terms",
        type=int,
        default=DEFAULT_TOP_TERMS,
        help="Maximum terms to return for each class direction.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="WARNING",
    )
    return parser


def main() -> None:
    """Run a prediction from command-line arguments and print JSON output."""
    parser = build_argument_parser()
    arguments = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, arguments.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        result = predict_news(
            arguments.title,
            arguments.text,
            model_path=arguments.model_path,
            top_terms=arguments.top_terms,
        )
    except (ModelLoadError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
