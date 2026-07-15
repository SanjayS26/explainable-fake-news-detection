"""Validation-only diagnostics for auditing unusually strong model results."""

import re
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline


CLASS_LABELS: tuple[int, int] = (0, 1)
CLASS_NAMES: tuple[str, str] = ("Fake", "Real")
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "LogisticRegression",
    "multinomial_nb": "MultinomialNB",
    "linear_svc": "LinearSVC",
}

SOURCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "reuters_token": re.compile(r"\breuters\b", flags=re.IGNORECASE),
    "reuters_dateline": re.compile(r"\(reuters\)\s*-", flags=re.IGNORECASE),
    "reuters_location_dateline": re.compile(
        r"\b(?:washington|london|moscow|new york|beirut|brussels|ankara|paris)"
        r"\s+\(reuters\)",
        flags=re.IGNORECASE,
    ),
    "reporting_credit": re.compile(
        r"\b(?:reporting|additional reporting|writing) by\b",
        flags=re.IGNORECASE,
    ),
    "editing_credit": re.compile(r"\bediting by\b", flags=re.IGNORECASE),
    "publisher_name": re.compile(
        r"\b(?:breitbart|infowars|newsmax|daily caller|politicususa|"
        r"21st century wire|reuters)\b",
        flags=re.IGNORECASE,
    ),
    "photo_or_image_credit": re.compile(
        r"\b(?:getty images?|photo by|image via|featured image)\b",
        flags=re.IGNORECASE,
    ),
    "social_media_formatting": re.compile(
        r"\b(?:pic\.twitter\.com|tweeted|twitter|facebook)\b",
        flags=re.IGNORECASE,
    ),
    "web_boilerplate": re.compile(
        r"\b(?:read more|click here|subscribe|this article was funded)\b",
        flags=re.IGNORECASE,
    ),
    "video_headline_format": re.compile(
        r"\b(?:watch|video)\b",
        flags=re.IGNORECASE,
    ),
}

TOP_FEATURE_PATTERNS: dict[str, re.Pattern[str]] = {
    "wire_service": re.compile(r"reuters|reporting|editing|wire"),
    "publisher": re.compile(
        r"breitbart|infowars|newsmax|caller|politicus|century wire"
    ),
    "location_or_dateline": re.compile(
        r"washington|london|moscow|york|beirut|brussels|ankara|paris"
    ),
    "formatting_or_media": re.compile(
        r"video|watch|featured|image|photo|twitter|tweet|pic|com|read"
    ),
    "boilerplate": re.compile(r"said|report|statement|according|official"),
}


def validation_classification_report(
    y_true: Any,
    y_predicted: Any,
) -> dict[str, Any]:
    """Return per-class and aggregate validation metrics."""
    return classification_report(
        y_true,
        y_predicted,
        labels=list(CLASS_LABELS),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )


def save_validation_confusion_matrices(
    matrices: dict[str, list[list[int]]],
    output_path: Path,
) -> None:
    """Save aligned validation confusion matrices for every baseline model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(matrices), figsize=(15, 4.8))
    axes_array = np.atleast_1d(axes)

    for axis, (model_name, matrix) in zip(axes_array, matrices.items(), strict=True):
        display = ConfusionMatrixDisplay(
            confusion_matrix=np.asarray(matrix, dtype=int),
            display_labels=CLASS_NAMES,
        )
        display.plot(
            ax=axis,
            cmap="Blues",
            colorbar=False,
            values_format=",d",
        )
        axis.set_title(MODEL_DISPLAY_NAMES[model_name])

    figure.suptitle("Validation confusion matrices", y=1.02)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def extract_top_features(
    pipeline: Pipeline,
    *,
    model_name: str,
    top_n: int = 40,
) -> pd.DataFrame:
    """Extract strongest signed TF-IDF coefficients for both classes."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    if hasattr(classifier, "coef_"):
        coefficients = np.asarray(classifier.coef_).reshape(-1)
    elif hasattr(classifier, "feature_log_prob_"):
        log_probabilities = np.asarray(classifier.feature_log_prob_)
        coefficients = log_probabilities[1] - log_probabilities[0]
    else:
        raise TypeError("Classifier does not expose signed feature importance.")

    fake_indices = np.argsort(coefficients)[:top_n]
    real_indices = np.argsort(coefficients)[::-1][:top_n]
    rows = []
    for predicted_class, indices in (
        ("Fake", fake_indices),
        ("Real", real_indices),
    ):
        for rank, feature_index in enumerate(indices, start=1):
            coefficient = float(coefficients[feature_index])
            rows.append(
                {
                    "model": model_name,
                    "predicted_class": predicted_class,
                    "rank": rank,
                    "feature": feature_names[feature_index],
                    "coefficient": coefficient,
                    "absolute_coefficient": abs(coefficient),
                }
            )
    return pd.DataFrame(rows)


def detect_suspicious_top_features(features: pd.DataFrame) -> pd.DataFrame:
    """Flag coefficient features that resemble source or formatting artifacts."""
    suspicious_rows = []
    for row in features.itertuples(index=False):
        normalized_feature = str(row.feature).lower()
        for category, pattern in TOP_FEATURE_PATTERNS.items():
            if pattern.search(normalized_feature):
                suspicious_rows.append({**row._asdict(), "artifact_category": category})
    return pd.DataFrame(suspicious_rows)


def calculate_source_pattern_prevalence(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Measure source/formatting pattern prevalence separately by class."""
    rows = []
    for label, class_name in zip(CLASS_LABELS, CLASS_NAMES, strict=True):
        class_text = dataframe.loc[dataframe["label"] == label, "content"].astype(str)
        for pattern_name, pattern in SOURCE_PATTERNS.items():
            match_count = int(class_text.str.contains(pattern, regex=True).sum())
            rows.append(
                {
                    "pattern": pattern_name,
                    "label": label,
                    "class_name": class_name,
                    "matches": match_count,
                    "total_articles": int(len(class_text)),
                    "prevalence": match_count / len(class_text),
                }
            )
    return pd.DataFrame(rows)


def find_exact_content_duplicates(
    dataframe_with_splits: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Summarize exact duplicate modeling content before model fitting."""
    duplicate_mask = dataframe_with_splits.duplicated("content", keep=False)
    duplicate_rows = dataframe_with_splits.loc[duplicate_mask].copy()
    duplicate_rows["content_sha256"] = duplicate_rows["content"].map(
        lambda value: sha256(str(value).encode("utf-8")).hexdigest()
    )

    if duplicate_rows.empty:
        empty_columns = [
            "content_sha256",
            "row_count",
            "labels",
            "splits",
            "cross_split",
            "cross_train_validation",
        ]
        return pd.DataFrame(columns=empty_columns), {
            "duplicate_groups": 0,
            "duplicate_rows": 0,
            "extra_duplicate_rows": 0,
            "cross_split_groups": 0,
            "cross_train_validation_groups": 0,
        }

    grouped_rows = []
    for content_hash, group in duplicate_rows.groupby("content_sha256"):
        splits = sorted(group["split"].unique())
        labels = sorted(int(label) for label in group["label"].unique())
        grouped_rows.append(
            {
                "content_sha256": content_hash,
                "row_count": int(len(group)),
                "labels": ",".join(str(label) for label in labels),
                "splits": ",".join(splits),
                "cross_split": len(splits) > 1,
                "cross_train_validation": (
                    "train" in splits and "validation" in splits
                ),
            }
        )
    duplicate_groups = pd.DataFrame(grouped_rows).sort_values(
        ["cross_train_validation", "row_count"],
        ascending=[False, False],
    )
    summary = {
        "duplicate_groups": int(len(duplicate_groups)),
        "duplicate_rows": int(duplicate_groups["row_count"].sum()),
        "extra_duplicate_rows": int(
            (duplicate_groups["row_count"] - 1).sum()
        ),
        "cross_split_groups": int(duplicate_groups["cross_split"].sum()),
        "cross_train_validation_groups": int(
            duplicate_groups["cross_train_validation"].sum()
        ),
    }
    return duplicate_groups, summary


def find_near_duplicate_matches(
    pipeline: Pipeline,
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame,
    *,
    similarity_threshold: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Find each validation row's closest training row using sparse TF-IDF."""
    vectorizer = pipeline.named_steps["tfidf"]
    train_matrix = vectorizer.transform(train_rows["content"])
    validation_matrix = vectorizer.transform(validation_rows["content"])

    neighbors = NearestNeighbors(
        n_neighbors=1,
        algorithm="brute",
        metric="cosine",
        n_jobs=-1,
    )
    neighbors.fit(train_matrix)
    distances, indices = neighbors.kneighbors(validation_matrix)
    similarities = np.clip(1.0 - distances[:, 0], 0.0, 1.0)
    closest_indices = indices[:, 0]

    matches = pd.DataFrame(
        {
            "validation_row_id": validation_rows["row_id"].to_numpy(),
            "training_row_id": train_rows.iloc[closest_indices]["row_id"].to_numpy(),
            "similarity": similarities,
            "validation_label": validation_rows["label"].to_numpy(dtype=int),
            "training_label": train_rows.iloc[closest_indices]["label"].to_numpy(
                dtype=int
            ),
            "exact_content_match": (
                validation_rows["content"].to_numpy()
                == train_rows.iloc[closest_indices]["content"].to_numpy()
            ),
        }
    )
    matches["same_label"] = (
        matches["validation_label"] == matches["training_label"]
    )

    near_matches = matches.loc[
        (matches["similarity"] >= similarity_threshold)
        & ~matches["exact_content_match"]
    ].sort_values("similarity", ascending=False)
    summary: dict[str, Any] = {
        "method": "training-fitted word TF-IDF plus brute-force sparse cosine",
        "validation_rows_checked": int(len(validation_rows)),
        "training_rows_compared": int(len(train_rows)),
        "similarity_threshold": similarity_threshold,
        "near_duplicate_matches": int(len(near_matches)),
        "near_duplicate_same_label_matches": int(near_matches["same_label"].sum()),
        "exact_matches_to_training": int(matches["exact_content_match"].sum()),
        "maximum_non_exact_similarity": float(
            matches.loc[~matches["exact_content_match"], "similarity"].max()
        ),
        "matches_at_or_above_0_95": int(
            (
                (matches["similarity"] >= 0.95)
                & ~matches["exact_content_match"]
            ).sum()
        ),
        "matches_at_or_above_0_99": int(
            (
                (matches["similarity"] >= 0.99)
                & ~matches["exact_content_match"]
            ).sum()
        ),
    }
    return near_matches.reset_index(drop=True), summary
