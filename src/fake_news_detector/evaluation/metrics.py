"""Calculate classification metrics and save the final confusion matrix."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)


CLASS_LABELS: tuple[int, int] = (0, 1)
CLASS_NAMES: tuple[str, str] = ("Fake (0)", "Real (1)")


def calculate_metrics(y_true: Any, y_predicted: Any) -> dict[str, Any]:
    """Calculate binary metrics, treating real news (label 1) as positive."""
    matrix = confusion_matrix(y_true, y_predicted, labels=list(CLASS_LABELS))
    return {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "precision": float(
            precision_score(y_true, y_predicted, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_predicted, pos_label=1, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_predicted, pos_label=1, zero_division=0)),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def calculate_detailed_metrics(y_true: Any, y_predicted: Any) -> dict[str, Any]:
    """Return per-class, macro, weighted, accuracy, and confusion metrics."""
    report = classification_report(
        y_true,
        y_predicted,
        labels=list(CLASS_LABELS),
        target_names=["fake", "real"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_predicted, labels=list(CLASS_LABELS))

    def report_metrics(section: str) -> dict[str, float]:
        """Extract JSON-safe scalar metrics from one report section."""
        section_values = report[section]
        return {
            "precision": float(section_values["precision"]),
            "recall": float(section_values["recall"]),
            "f1": float(section_values["f1-score"]),
            "support": int(section_values["support"]),
        }

    return {
        "accuracy": float(report["accuracy"]),
        "per_class": {
            "fake": report_metrics("fake"),
            "real": report_metrics("real"),
        },
        "macro_avg": report_metrics("macro avg"),
        "weighted_avg": report_metrics("weighted avg"),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def save_confusion_matrix(
    y_true: Any,
    y_predicted: Any,
    output_path: Path,
    *,
    title: str,
) -> None:
    """Save one compact, labeled confusion matrix figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_predicted, labels=list(CLASS_LABELS))

    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False, values_format=",d")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
