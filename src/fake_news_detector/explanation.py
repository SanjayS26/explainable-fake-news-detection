"""Local term contributions for fitted TF-IDF and LinearSVC pipelines.

The returned terms explain how this model reached its dataset-classification
decision. They do not establish whether any claim or article is factually true.
"""

from typing import TypedDict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data_loader import combine_title_and_text


DEFAULT_TOP_TERMS: int = 10
EXPLANATION_DISCLAIMER: str = (
    "These terms explain this model's dataset-classification decision; "
    "they do not prove whether the article is factually true or false."
)


class TermContribution(TypedDict):
    """One article term and its signed contribution to the SVC margin."""

    term: str
    contribution: float


class LocalExplanation(TypedDict):
    """JSON-compatible local explanation for one article."""

    top_fake_terms: list[TermContribution]
    top_real_terms: list[TermContribution]
    disclaimer: str


class ExplanationError(RuntimeError):
    """Raised when a pipeline cannot provide a local term explanation."""


def _pipeline_components(
    pipeline: Pipeline,
) -> tuple[list[tuple[str, object]], TfidfVectorizer, LinearSVC]:
    """Return preprocessing steps, fitted TF-IDF, and fitted LinearSVC."""
    step_names = [name for name, _ in pipeline.steps]
    if "tfidf" not in step_names or "classifier" not in step_names:
        raise ExplanationError("Pipeline must contain tfidf and classifier steps.")

    tfidf_index = step_names.index("tfidf")
    classifier_index = step_names.index("classifier")
    if classifier_index != len(step_names) - 1 or classifier_index <= tfidf_index:
        raise ExplanationError("Classifier must be the final step after TF-IDF.")

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(
        vectorizer,
        "vocabulary_",
    ):
        raise ExplanationError("Pipeline must contain a fitted TF-IDF vectorizer.")
    if not isinstance(classifier, LinearSVC) or not hasattr(classifier, "coef_"):
        raise ExplanationError("Pipeline must contain a fitted LinearSVC classifier.")
    if classifier.coef_.shape[0] != 1 or tuple(classifier.classes_) != (0, 1):
        raise ExplanationError("Explanation requires binary LinearSVC labels 0 and 1.")

    return pipeline.steps[:tfidf_index], vectorizer, classifier


def _rank_contributions(
    terms: np.ndarray,
    scores: np.ndarray,
    *,
    supports_real: bool,
    top_n: int,
) -> list[TermContribution]:
    """Return the strongest signed term contributions for one class direction."""
    contributions = [
        TermContribution(term=str(term), contribution=float(score))
        for term, score in zip(terms, scores, strict=True)
        if (score > 0 if supports_real else score < 0)
    ]
    contributions.sort(
        key=lambda item: (-abs(item["contribution"]), item["term"]),
    )
    return contributions[:top_n]


def explain_content(
    pipeline: Pipeline,
    content: str,
    *,
    top_n: int = DEFAULT_TOP_TERMS,
) -> LocalExplanation:
    """Explain one combined article using its non-zero local term contributions."""
    if not content.strip():
        raise ValueError("Combined article content must be non-empty.")
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    preprocessing_steps, vectorizer, classifier = _pipeline_components(pipeline)
    preprocessed_articles: object = np.asarray([content], dtype=object)
    for step_name, transformer in preprocessing_steps:
        if not hasattr(transformer, "transform"):
            raise ExplanationError(
                f"Preprocessing step {step_name!r} has no transform method."
            )
        preprocessed_articles = transformer.transform(preprocessed_articles)

    article_vector = vectorizer.transform(preprocessed_articles)
    if article_vector.nnz == 0:
        return {
            "top_fake_terms": [],
            "top_real_terms": [],
            "disclaimer": EXPLANATION_DISCLAIMER,
        }

    feature_indices = article_vector.indices
    feature_names = vectorizer.get_feature_names_out()[feature_indices]
    local_scores = article_vector.data * classifier.coef_[0, feature_indices]
    return {
        "top_fake_terms": _rank_contributions(
            feature_names,
            local_scores,
            supports_real=False,
            top_n=top_n,
        ),
        "top_real_terms": _rank_contributions(
            feature_names,
            local_scores,
            supports_real=True,
            top_n=top_n,
        ),
        "disclaimer": EXPLANATION_DISCLAIMER,
    }


def explain_news(
    pipeline: Pipeline,
    title: str,
    text: str,
    *,
    top_n: int = DEFAULT_TOP_TERMS,
) -> LocalExplanation:
    """Combine a title/body pair with the prediction-time logic and explain it."""
    content = combine_title_and_text(title, text)
    if not content:
        raise ValueError("At least one of title or article text must be non-empty.")
    return explain_content(pipeline, content, top_n=top_n)
