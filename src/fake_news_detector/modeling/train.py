"""Train, select, evaluate, and save the baseline fake-news pipeline."""

import argparse
import json
import logging
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone

from ..config import (
    BASELINE_METRICS_PATH,
    BASELINE_PIPELINE_PATH,
    FAKE_NEWS_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLIT_MANIFEST_PATH,
    TEST_CONFUSION_MATRIX_PATH,
    TEST_RATIO,
    TRAIN_RATIO,
    TRUE_NEWS_PATH,
    VALIDATION_RATIO,
)
from ..data_loader import load_news_dataset
from ..evaluation.metrics import calculate_metrics, save_confusion_matrix
from .baselines import (
    DEFAULT_MAX_FEATURES,
    baseline_configurations,
    build_baseline_pipelines,
)
from .splitting import DatasetSplits, build_split_manifest, create_dataset_splits


LOGGER = logging.getLogger(__name__)


def select_best_model(validation_results: dict[str, dict[str, Any]]) -> str:
    """Select a model using validation F1, with deterministic tie-breakers."""
    if not validation_results:
        raise ValueError("At least one validation result is required.")
    return max(
        validation_results,
        key=lambda name: (
            validation_results[name]["metrics"]["f1"],
            validation_results[name]["metrics"]["accuracy"],
            name,
        ),
    )


def _class_distribution(labels: pd.Series) -> dict[str, int]:
    """Return sorted class counts with JSON-compatible keys and values."""
    counts = labels.value_counts().sort_index()
    return {str(label): int(count) for label, count in counts.items()}


def _split_summary(splits: DatasetSplits) -> dict[str, dict[str, Any]]:
    """Describe split sizes and class balance for the metrics report."""
    return {
        name: {
            "rows": int(len(rows)),
            "class_distribution": _class_distribution(rows["label"]),
        }
        for name, rows in (
            ("train", splits.train),
            ("validation", splits.validation),
            ("test", splits.test),
        )
    }


def _dataset_fingerprint(split_manifest: pd.DataFrame) -> str:
    """Hash sorted stable row IDs to identify the exact cleaned dataset."""
    ordered_ids = "\n".join(sorted(split_manifest["row_id"].astype(str)))
    return sha256(ordered_ids.encode("utf-8")).hexdigest()


def _save_json(payload: dict[str, Any], output_path: Path) -> None:
    """Write a human-readable JSON artifact."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _portable_artifact_path(path: Path) -> str:
    """Prefer a repository-relative artifact path for portable reports."""
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved_path)


def run_training(
    *,
    fake_path: Path = FAKE_NEWS_PATH,
    true_path: Path = TRUE_NEWS_PATH,
    model_output: Path = BASELINE_PIPELINE_PATH,
    metrics_output: Path = BASELINE_METRICS_PATH,
    split_manifest_output: Path = SPLIT_MANIFEST_PATH,
    confusion_matrix_output: Path = TEST_CONFUSION_MATRIX_PATH,
    random_state: int = RANDOM_SEED,
    max_features: int = DEFAULT_MAX_FEATURES,
) -> dict[str, Any]:
    """Run baseline selection and final evaluation, then persist all artifacts."""
    LOGGER.info("Loading the cleaned content-only modeling dataset")
    dataset = load_news_dataset(
        fake_path=fake_path,
        true_path=true_path,
        random_state=random_state,
    )
    splits = create_dataset_splits(dataset, random_state=random_state)
    split_manifest = build_split_manifest(splits)
    split_manifest_output.parent.mkdir(parents=True, exist_ok=True)
    split_manifest.to_csv(split_manifest_output, index=False)
    LOGGER.info(
        "Created stratified splits: train=%d, validation=%d, test=%d",
        len(splits.train),
        len(splits.validation),
        len(splits.test),
    )

    candidate_templates = build_baseline_pipelines(
        random_state=random_state,
        max_features=max_features,
    )
    configurations = baseline_configurations(
        max_features,
        random_state=random_state,
    )
    validation_results: dict[str, dict[str, Any]] = {}

    for model_name, template in candidate_templates.items():
        LOGGER.info("Fitting validation candidate: %s", model_name)
        candidate = clone(template)
        candidate.fit(splits.train["content"], splits.train["label"])
        validation_predictions = candidate.predict(splits.validation["content"])
        validation_metrics = calculate_metrics(
            splits.validation["label"],
            validation_predictions,
        )
        validation_results[model_name] = {
            "configuration": configurations[model_name],
            "metrics": validation_metrics,
        }
        LOGGER.info(
            "%s validation metrics: accuracy=%.4f precision=%.4f "
            "recall=%.4f f1=%.4f",
            model_name,
            validation_metrics["accuracy"],
            validation_metrics["precision"],
            validation_metrics["recall"],
            validation_metrics["f1"],
        )

    selected_model = select_best_model(validation_results)
    LOGGER.info("Selected %s using validation F1", selected_model)

    final_training_rows = pd.concat(
        [splits.train, splits.validation],
        ignore_index=True,
    )
    final_pipeline = clone(candidate_templates[selected_model])
    final_pipeline.fit(
        final_training_rows["content"],
        final_training_rows["label"],
    )

    LOGGER.info("Evaluating the selected pipeline once on the untouched test set")
    test_predictions = final_pipeline.predict(splits.test["content"])
    test_metrics = calculate_metrics(splits.test["label"], test_predictions)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_output, compress=3)
    save_confusion_matrix(
        splits.test["label"],
        test_predictions,
        confusion_matrix_output,
        title=(
            "Test confusion matrix — "
            f"{configurations[selected_model]['classifier']['type']}"
        ),
    )

    metrics_payload: dict[str, Any] = {
        "feature": "content",
        "excluded_features": [
            "date",
            "subject",
            "source_dataset",
            "raw_file_identity",
        ],
        "random_state": random_state,
        "split_ratios": {
            "train": TRAIN_RATIO,
            "validation": VALIDATION_RATIO,
            "test": TEST_RATIO,
        },
        "split_summary": _split_summary(splits),
        "dataset_fingerprint_sha256": _dataset_fingerprint(split_manifest),
        "selection_metric": "validation_f1",
        "positive_class": {"label": 1, "name": "real"},
        "validation_results": validation_results,
        "selected_model": selected_model,
        "final_refit_rows": int(len(final_training_rows)),
        "test_metrics": test_metrics,
        "artifacts": {
            "pipeline": _portable_artifact_path(model_output),
            "split_manifest": _portable_artifact_path(split_manifest_output),
            "test_confusion_matrix": _portable_artifact_path(
                confusion_matrix_output
            ),
        },
    }
    _save_json(metrics_payload, metrics_output)
    LOGGER.info(
        "Final test metrics: accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1"],
    )
    LOGGER.info("Saved fitted pipeline to %s", model_output)
    LOGGER.info("Saved metrics to %s", metrics_output)
    return metrics_payload


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for baseline training."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate leakage-safe fake-news baseline pipelines.",
    )
    parser.add_argument("--fake-path", type=Path, default=FAKE_NEWS_PATH)
    parser.add_argument("--true-path", type=Path, default=TRUE_NEWS_PATH)
    parser.add_argument("--model-output", type=Path, default=BASELINE_PIPELINE_PATH)
    parser.add_argument("--metrics-output", type=Path, default=BASELINE_METRICS_PATH)
    parser.add_argument(
        "--split-manifest-output",
        type=Path,
        default=SPLIT_MANIFEST_PATH,
    )
    parser.add_argument(
        "--confusion-matrix-output",
        type=Path,
        default=TEST_CONFUSION_MATRIX_PATH,
    )
    parser.add_argument("--random-state", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_MAX_FEATURES,
        help="Maximum TF-IDF vocabulary size.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run baseline training from the command line."""
    args = parse_arguments(arguments)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_training(
        fake_path=args.fake_path,
        true_path=args.true_path,
        model_output=args.model_output,
        metrics_output=args.metrics_output,
        split_manifest_output=args.split_manifest_output,
        confusion_matrix_output=args.confusion_matrix_output,
        random_state=args.random_state,
        max_features=args.max_features,
    )


if __name__ == "__main__":
    main()
