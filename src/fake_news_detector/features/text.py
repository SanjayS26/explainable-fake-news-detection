"""Reusable, optional text cleaning for source-boilerplate experiments."""

import re
from collections.abc import Iterable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


REUTERS_DATELINE = re.compile(
    r"\b[A-Z][A-Z .,'/\-]{2,60}\s+\(Reuters\)\s*-\s*"
)
PARENTHETICAL_CREDIT = re.compile(
    r"\((?:Reporting|Additional reporting|Writing) by [^)]{1,300}\)",
    flags=re.IGNORECASE,
)
TRAILING_CREDIT = re.compile(
    r"\s+(?:Reporting|Additional reporting|Writing) by [^.;]{1,160}"
    r"(?:;\s*Editing by [^.;]{1,160})?\.?\s*$",
    flags=re.IGNORECASE,
)
SAP_DISCLOSURE = re.compile(
    r"This article was funded in part by SAP\..*?production\.",
    flags=re.IGNORECASE,
)
FEATURED_IMAGE = re.compile(
    r"\s*Featured image(?:\s+via|:).*?$",
    flags=re.IGNORECASE,
)
WHITESPACE = re.compile(r"\s+")


def remove_source_boilerplate(text: str) -> str:
    """Remove a conservative set of obvious wire/source boilerplate patterns."""
    cleaned_text = REUTERS_DATELINE.sub("", text)
    cleaned_text = PARENTHETICAL_CREDIT.sub("", cleaned_text)
    cleaned_text = TRAILING_CREDIT.sub("", cleaned_text)
    cleaned_text = SAP_DISCLOSURE.sub("", cleaned_text)
    cleaned_text = FEATURED_IMAGE.sub("", cleaned_text)
    return WHITESPACE.sub(" ", cleaned_text).strip()


class SourceBoilerplateCleaner(TransformerMixin, BaseEstimator):
    """Apply optional source-boilerplate removal inside a sklearn Pipeline."""

    def fit(
        self,
        texts: Iterable[str],
        labels: Any = None,
    ) -> "SourceBoilerplateCleaner":
        """Return the stateless transformer without learning from the data."""
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        """Return boilerplate-cleaned text strings."""
        return np.asarray(
            [remove_source_boilerplate(str(text)) for text in texts],
            dtype=object,
        )
