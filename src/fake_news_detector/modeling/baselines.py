"""Build leakage-safe baseline text-classification pipelines."""

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ..config import RANDOM_SEED
from ..features.text import SourceBoilerplateCleaner


DEFAULT_MAX_FEATURES: int = 75_000


def build_baseline_pipelines(
    *,
    random_state: int = RANDOM_SEED,
    max_features: int = DEFAULT_MAX_FEATURES,
    remove_boilerplate: bool = False,
) -> dict[str, Pipeline]:
    """Return unfitted TF-IDF pipelines for the three baseline classifiers."""
    classifiers = {
        "logistic_regression": LogisticRegression(
            C=1.0,
            max_iter=1_000,
            solver="liblinear",
            random_state=random_state,
        ),
        "multinomial_nb": MultinomialNB(alpha=0.5),
        "linear_svc": LinearSVC(
            C=1.0,
            dual="auto",
            random_state=random_state,
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    for name, classifier in classifiers.items():
        steps = []
        if remove_boilerplate:
            steps.append(("source_boilerplate_cleaner", SourceBoilerplateCleaner()))
        steps.extend(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        strip_accents="unicode",
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        max_features=max_features,
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", classifier),
            ]
        )
        pipelines[name] = Pipeline(steps=steps)
    return pipelines


def baseline_configurations(
    max_features: int,
    *,
    random_state: int = RANDOM_SEED,
) -> dict[str, dict[str, Any]]:
    """Return JSON-serializable descriptions of the baseline configurations."""
    tfidf_settings: dict[str, Any] = {
        "lowercase": True,
        "strip_accents": "unicode",
        "stop_words": "english",
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_df": 0.95,
        "max_features": max_features,
        "sublinear_tf": True,
    }
    return {
        "logistic_regression": {
            "tfidf": tfidf_settings,
            "classifier": {
                "type": "LogisticRegression",
                "C": 1.0,
                "max_iter": 1_000,
                "solver": "liblinear",
                "random_state": random_state,
            },
        },
        "multinomial_nb": {
            "tfidf": tfidf_settings,
            "classifier": {"type": "MultinomialNB", "alpha": 0.5},
        },
        "linear_svc": {
            "tfidf": tfidf_settings,
            "classifier": {
                "type": "LinearSVC",
                "C": 1.0,
                "dual": "auto",
                "random_state": random_state,
            },
        },
    }
