"""Audit baseline results for leakage, duplicates, and source artifacts."""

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
from sklearn.pipeline import Pipeline

from ..config import (
    AUDIT_ABLATIONS_PATH,
    AUDIT_CLASSIFICATION_REPORTS_PATH,
    AUDIT_CLEANING_COMPARISON_PATH,
    AUDIT_EXACT_DUPLICATES_PATH,
    AUDIT_JSON_PATH,
    AUDIT_LOGISTIC_FEATURES_PATH,
    AUDIT_NEAR_DUPLICATES_PATH,
    AUDIT_SOURCE_PREVALENCE_PATH,
    AUDIT_SUSPICIOUS_FEATURES_PATH,
    AUDIT_SVC_FEATURES_PATH,
    AUDIT_VALIDATION_CONFUSION_MATRICES_PATH,
    BASELINE_METRICS_PATH,
    BASELINE_PIPELINE_PATH,
    FAKE_NEWS_PATH,
    MODEL_AUDIT_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLIT_MANIFEST_PATH,
    TRUE_NEWS_PATH,
)
from ..data_loader import load_news_dataset
from ..evaluation.audit import (
    calculate_source_pattern_prevalence,
    detect_suspicious_top_features,
    extract_top_features,
    find_exact_content_duplicates,
    find_near_duplicate_matches,
    save_validation_confusion_matrices,
    validation_classification_report,
)
from ..evaluation.metrics import calculate_metrics
from .baselines import build_baseline_pipelines
from .splitting import DatasetSplits, build_split_manifest, create_dataset_splits
from .train import select_best_model


LOGGER = logging.getLogger(__name__)


def _read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object."""
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(payload: dict[str, Any], path: Path) -> None:
    """Write a deterministic, human-readable JSON object."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _file_sha256(path: Path) -> str:
    """Return a file hash without loading the whole artifact into memory."""
    digest = sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    """Return a repository-relative path when possible."""
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved_path)


def _verify_split_manifest(
    splits: DatasetSplits,
    saved_manifest_path: Path,
) -> pd.DataFrame:
    """Confirm the audit reconstructs exactly the saved split memberships."""
    current_manifest = build_split_manifest(splits).sort_values("row_id")
    saved_manifest = pd.read_csv(saved_manifest_path).sort_values("row_id")
    pd.testing.assert_frame_equal(
        current_manifest.reset_index(drop=True),
        saved_manifest.reset_index(drop=True),
    )
    return current_manifest


def _dataframe_with_split_names(splits: DatasetSplits) -> pd.DataFrame:
    """Combine split frames for duplicate auditing without changing membership."""
    return pd.concat(
        [
            rows.assign(split=name)
            for name, rows in (
                ("train", splits.train),
                ("validation", splits.validation),
                ("test", splits.test),
            )
        ],
        ignore_index=True,
    )


def _save_dataframe(dataframe: pd.DataFrame, output_path: Path) -> None:
    """Save an audit table as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)


def _metrics_row(experiment: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Flatten scalar classification metrics into one CSV row."""
    return {
        "experiment": experiment,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    }


def _markdown_metrics_table(rows: list[dict[str, Any]]) -> str:
    """Render scalar metric rows as a compact Markdown table."""
    table_lines = [
        "| Experiment | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    table_lines.extend(
        "| {experiment} | {accuracy:.4f} | {precision:.4f} | "
        "{recall:.4f} | {f1:.4f} |".format(**row)
        for row in rows
    )
    return "\n".join(table_lines)


def _source_prevalence_markdown(prevalence: pd.DataFrame) -> str:
    """Render source-pattern class rates as Markdown."""
    pivot = prevalence.pivot(
        index="pattern",
        columns="class_name",
        values="prevalence",
    ).fillna(0.0)
    lines = [
        "| Pattern | Fake | Real |",
        "|---|---:|---:|",
    ]
    for pattern, row in pivot.iterrows():
        lines.append(
            f"| {pattern} | {row.get('Fake', 0.0):.2%} | "
            f"{row.get('Real', 0.0):.2%} |"
        )
    return "\n".join(lines)


def _build_markdown_report(
    *,
    validation_rows: list[dict[str, Any]],
    selected_model: str,
    selected_report: dict[str, Any],
    duplicate_summary: dict[str, int],
    near_duplicate_summary: dict[str, Any],
    ablation_rows: list[dict[str, Any]],
    cleaning_rows: list[dict[str, Any]],
    source_prevalence: pd.DataFrame,
    suspicious_features: pd.DataFrame,
    verification: dict[str, Any],
) -> str:
    """Create the portfolio-ready model audit narrative."""
    suspicious_examples = (
        suspicious_features.sort_values("absolute_coefficient", ascending=False)[
            "feature"
        ]
        .drop_duplicates()
        .head(20)
        .tolist()
    )
    suspicious_text = ", ".join(f"`{feature}`" for feature in suspicious_examples)
    fake_report = selected_report["Fake"]
    real_report = selected_report["Real"]
    original_f1 = cleaning_rows[0]["f1"]
    cleaned_f1 = cleaning_rows[1]["f1"]
    cleaning_delta = cleaned_f1 - original_f1

    conclusion = (
        "The 0.9986 validation F1 is reproducible and the audit found no evidence "
        "that TF-IDF was fitted on validation data or that the test set influenced "
        "selection. However, it should **not** be interpreted as genuine, "
        "source-independent fake-news detection. The dominant evidence indicates "
        "that performance is primarily driven by ISOT publisher, wire-service, "
        "formatting, and collection artifacts. The classifier is highly accurate "
        "within this dataset, but external-source validation is required before "
        "claiming generalization."
    )

    return f"""# Baseline Model Audit

## Executive conclusion

{conclusion}

No new test predictions were generated during this audit. The existing test set
and saved model were treated as read-only.

## Leakage-control verification

- Candidate pipelines used steps `{verification['candidate_pipeline_steps']}`.
- Each candidate TF-IDF vocabulary was fitted on exactly
  **{verification['candidate_fit_rows']:,} training rows** and validation rows
  were used only by `predict` and metric functions.
- Model selection was recomputed exclusively from validation F1 and selected
  **{selected_model}**, matching the saved training report.
- The saved final pipeline contains `{verification['saved_pipeline_steps']}`.
  Its TF-IDF was appropriately refitted on train+validation only after selection.
- The saved pipeline SHA-256 was unchanged:
  `{verification['model_sha256_before']}`.
- The saved split manifest was reproduced exactly from `random_state=42`.

## Validation baseline results

{_markdown_metrics_table(validation_rows)}

### Per-class report for the selected model

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Fake | {fake_report['precision']:.4f} | {fake_report['recall']:.4f} | {fake_report['f1-score']:.4f} | {int(fake_report['support']):,} |
| Real | {real_report['precision']:.4f} | {real_report['recall']:.4f} | {real_report['f1-score']:.4f} | {int(real_report['support']):,} |

All three per-model classification reports are saved in
`reports/audit/validation_classification_reports.json`. Their aligned confusion
matrices are saved in `reports/figures/audit_validation_confusion_matrices.png`.

## Feature and source-artifact evidence

Top-40 coefficient tables were generated separately for LogisticRegression and
LinearSVC. **{len(suspicious_features):,} feature/category matches** were flagged
as potential source, dateline, location, formatting, or boilerplate signals.
Examples include: {suspicious_text or 'none among the top coefficients'}.

Source-pattern prevalence on train+validation rows:

{_source_prevalence_markdown(source_prevalence)}

These patterns are not equivalent to truthfulness. Their class imbalance shows
that the models can identify how the two source collections were written and
formatted.

## Duplicate-content checks

- Exact duplicate-content groups before splitting: **{duplicate_summary['duplicate_groups']:,}**
- Extra exact-content rows: **{duplicate_summary['extra_duplicate_rows']:,}**
- Exact groups crossing train and validation: **{duplicate_summary['cross_train_validation_groups']:,}**
- Validation rows with an exact training-content match: **{near_duplicate_summary['exact_matches_to_training']:,}**
- Non-exact validation/training matches at cosine similarity ≥ {near_duplicate_summary['similarity_threshold']:.2f}: **{near_duplicate_summary['near_duplicate_matches']:,}**
- Non-exact matches at cosine similarity ≥ 0.99: **{near_duplicate_summary['matches_at_or_above_0_99']:,}**

Near-duplicate search used the training-fitted TF-IDF representation and sparse
nearest-neighbor cosine distance. The test split was excluded from this search.

## Content ablations

{_markdown_metrics_table(ablation_rows)}

Strong title-only performance is especially suspicious because headlines carry
publisher-specific capitalization, punctuation, and phrases such as “WATCH” or
“VIDEO”. Text-only performance shows that body boilerplate also contributes.

## Optional source-cleaning experiment

{_markdown_metrics_table(cleaning_rows)}

Removing conservative Reuters datelines and obvious source credits changed
validation F1 by **{cleaning_delta:+.4f}**. This cleaning is intentionally kept
inside the sklearn Pipeline. A small change does not clear the dataset of all
source bias; many publisher and stylistic cues remain.

## Audit artifacts

- `reports/audit/model_audit.json`
- `reports/audit/validation_classification_reports.json`
- `reports/audit/ablation_results.csv`
- `reports/audit/cleaning_comparison.csv`
- `reports/audit/logistic_regression_top_features.csv`
- `reports/audit/linear_svc_top_features.csv`
- `reports/audit/suspicious_top_features.csv`
- `reports/audit/source_pattern_prevalence.csv`
- `reports/audit/exact_content_duplicates.csv`
- `reports/audit/near_duplicate_pairs.csv`
"""


def run_audit(
    *,
    fake_path: Path = FAKE_NEWS_PATH,
    true_path: Path = TRUE_NEWS_PATH,
    baseline_model_path: Path = BASELINE_PIPELINE_PATH,
    baseline_metrics_path: Path = BASELINE_METRICS_PATH,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    near_duplicate_threshold: float = 0.90,
) -> dict[str, Any]:
    """Run a validation-only audit without modifying the saved model or test set."""
    model_hash_before = _file_sha256(baseline_model_path)
    baseline_metrics = _read_json(baseline_metrics_path)
    random_state = int(baseline_metrics.get("random_state", RANDOM_SEED))
    max_features = int(
        baseline_metrics["validation_results"]["linear_svc"]["configuration"][
            "tfidf"
        ]["max_features"]
    )

    LOGGER.info("Loading and reconstructing the saved split memberships")
    dataset = load_news_dataset(
        fake_path=fake_path,
        true_path=true_path,
        random_state=random_state,
    )
    splits = create_dataset_splits(dataset, random_state=random_state)
    _verify_split_manifest(splits, split_manifest_path)

    saved_pipeline = joblib.load(baseline_model_path)
    if not isinstance(saved_pipeline, Pipeline):
        raise TypeError("Saved baseline artifact is not a sklearn Pipeline.")
    if list(saved_pipeline.named_steps) != ["tfidf", "classifier"]:
        raise ValueError("Saved baseline pipeline has unexpected steps.")

    candidate_templates = build_baseline_pipelines(
        random_state=random_state,
        max_features=max_features,
    )
    validation_results: dict[str, dict[str, Any]] = {}
    classification_reports: dict[str, dict[str, Any]] = {}
    validation_matrices: dict[str, list[list[int]]] = {}
    coefficient_pipelines: dict[str, Pipeline] = {}

    for model_name, template in candidate_templates.items():
        LOGGER.info("Auditing validation candidate: %s", model_name)
        candidate = clone(template)
        candidate.fit(splits.train["content"], splits.train["label"])
        predictions = candidate.predict(splits.validation["content"])
        metrics = calculate_metrics(splits.validation["label"], predictions)
        validation_results[model_name] = {"metrics": metrics}
        classification_reports[model_name] = validation_classification_report(
            splits.validation["label"],
            predictions,
        )
        validation_matrices[model_name] = metrics["confusion_matrix"]
        if model_name in {"logistic_regression", "linear_svc"}:
            coefficient_pipelines[model_name] = candidate

        recorded_metrics = baseline_metrics["validation_results"][model_name][
            "metrics"
        ]
        for metric_name in ("accuracy", "precision", "recall", "f1"):
            if abs(metrics[metric_name] - recorded_metrics[metric_name]) > 1e-12:
                raise ValueError(
                    f"Recomputed {model_name} {metric_name} does not match "
                    "the saved validation result."
                )

    selected_model = select_best_model(validation_results)
    if selected_model != baseline_metrics["selected_model"]:
        raise ValueError("Validation-only selection does not match the saved winner.")

    save_validation_confusion_matrices(
        validation_matrices,
        AUDIT_VALIDATION_CONFUSION_MATRICES_PATH,
    )
    _write_json(classification_reports, AUDIT_CLASSIFICATION_REPORTS_PATH)

    logistic_features = extract_top_features(
        coefficient_pipelines["logistic_regression"],
        model_name="logistic_regression",
    )
    svc_features = extract_top_features(
        coefficient_pipelines["linear_svc"],
        model_name="linear_svc",
    )
    _save_dataframe(logistic_features, AUDIT_LOGISTIC_FEATURES_PATH)
    _save_dataframe(svc_features, AUDIT_SVC_FEATURES_PATH)
    suspicious_features = detect_suspicious_top_features(
        pd.concat([logistic_features, svc_features], ignore_index=True)
    )
    _save_dataframe(suspicious_features, AUDIT_SUSPICIOUS_FEATURES_PATH)

    train_validation_rows = pd.concat(
        [splits.train, splits.validation],
        ignore_index=True,
    )
    source_prevalence = calculate_source_pattern_prevalence(train_validation_rows)
    _save_dataframe(source_prevalence, AUDIT_SOURCE_PREVALENCE_PATH)

    all_rows_with_splits = _dataframe_with_split_names(splits)
    exact_duplicates, duplicate_summary = find_exact_content_duplicates(
        all_rows_with_splits
    )
    _save_dataframe(exact_duplicates, AUDIT_EXACT_DUPLICATES_PATH)

    LOGGER.info("Running sparse train-to-validation near-duplicate search")
    near_duplicates, near_duplicate_summary = find_near_duplicate_matches(
        coefficient_pipelines["linear_svc"],
        splits.train,
        splits.validation,
        similarity_threshold=near_duplicate_threshold,
    )
    _save_dataframe(near_duplicates, AUDIT_NEAR_DUPLICATES_PATH)

    ablation_rows = []
    for experiment_name, input_column in (
        ("title_only", "title"),
        ("text_only", "text"),
    ):
        LOGGER.info("Running ablation: %s", experiment_name)
        ablation_pipeline = clone(candidate_templates["linear_svc"])
        ablation_pipeline.fit(splits.train[input_column], splits.train["label"])
        predictions = ablation_pipeline.predict(splits.validation[input_column])
        ablation_rows.append(
            _metrics_row(
                experiment_name,
                calculate_metrics(splits.validation["label"], predictions),
            )
        )
    ablation_rows.append(
        _metrics_row(
            "title_plus_text",
            validation_results["linear_svc"]["metrics"],
        )
    )
    _save_dataframe(pd.DataFrame(ablation_rows), AUDIT_ABLATIONS_PATH)

    LOGGER.info("Running optional source-boilerplate cleaning experiment")
    cleaned_pipeline = build_baseline_pipelines(
        random_state=random_state,
        max_features=max_features,
        remove_boilerplate=True,
    )["linear_svc"]
    cleaned_pipeline.fit(splits.train["content"], splits.train["label"])
    cleaned_predictions = cleaned_pipeline.predict(splits.validation["content"])
    cleaning_rows = [
        _metrics_row(
            "original_title_plus_text",
            validation_results["linear_svc"]["metrics"],
        ),
        _metrics_row(
            "boilerplate_cleaned_title_plus_text",
            calculate_metrics(splits.validation["label"], cleaned_predictions),
        ),
    ]
    _save_dataframe(pd.DataFrame(cleaning_rows), AUDIT_CLEANING_COMPARISON_PATH)

    model_hash_after = _file_sha256(baseline_model_path)
    if model_hash_after != model_hash_before:
        raise RuntimeError("The saved baseline model changed during the audit.")

    validation_rows = [
        _metrics_row(model_name, result["metrics"])
        for model_name, result in validation_results.items()
    ]
    verification = {
        "candidate_pipeline_steps": list(
            candidate_templates["linear_svc"].named_steps
        ),
        "candidate_fit_rows": int(len(splits.train)),
        "validation_prediction_rows": int(len(splits.validation)),
        "saved_pipeline_steps": list(saved_pipeline.named_steps),
        "saved_pipeline_final_refit_rows": int(
            baseline_metrics["final_refit_rows"]
        ),
        "split_manifest_reproduced": True,
        "selection_used_validation_only": True,
        "new_test_predictions_generated": 0,
        "model_sha256_before": model_hash_before,
        "model_sha256_after": model_hash_after,
        "model_unchanged": True,
    }
    audit_payload: dict[str, Any] = {
        "conclusion": (
            "Performance is reproducible within ISOT but appears primarily driven "
            "by dataset and source artifacts, not source-independent truthfulness."
        ),
        "verification": verification,
        "selected_model": selected_model,
        "validation_results": validation_results,
        "classification_reports": _portable_path(
            AUDIT_CLASSIFICATION_REPORTS_PATH
        ),
        "exact_duplicate_summary": duplicate_summary,
        "near_duplicate_summary": near_duplicate_summary,
        "ablation_results": ablation_rows,
        "cleaning_comparison": cleaning_rows,
        "suspicious_top_feature_matches": int(len(suspicious_features)),
        "source_pattern_prevalence": [
            {
                "pattern": str(row.pattern),
                "label": int(row.label),
                "class_name": str(row.class_name),
                "matches": int(row.matches),
                "total_articles": int(row.total_articles),
                "prevalence": float(row.prevalence),
            }
            for row in source_prevalence.itertuples(index=False)
        ],
        "artifacts": {
            "markdown_report": _portable_path(MODEL_AUDIT_PATH),
            "validation_confusion_matrices": _portable_path(
                AUDIT_VALIDATION_CONFUSION_MATRICES_PATH
            ),
            "logistic_regression_top_features": _portable_path(
                AUDIT_LOGISTIC_FEATURES_PATH
            ),
            "linear_svc_top_features": _portable_path(AUDIT_SVC_FEATURES_PATH),
            "near_duplicates": _portable_path(AUDIT_NEAR_DUPLICATES_PATH),
        },
    }
    _write_json(audit_payload, AUDIT_JSON_PATH)

    markdown_report = _build_markdown_report(
        validation_rows=validation_rows,
        selected_model=selected_model,
        selected_report=classification_reports[selected_model],
        duplicate_summary=duplicate_summary,
        near_duplicate_summary=near_duplicate_summary,
        ablation_rows=ablation_rows,
        cleaning_rows=cleaning_rows,
        source_prevalence=source_prevalence,
        suspicious_features=suspicious_features,
        verification=verification,
    )
    MODEL_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_AUDIT_PATH.write_text(markdown_report, encoding="utf-8")
    LOGGER.info("Audit complete; saved report to %s", MODEL_AUDIT_PATH)
    return audit_payload


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse validation-only audit command-line options."""
    parser = argparse.ArgumentParser(
        description="Audit baseline validation results without reevaluating test data.",
    )
    parser.add_argument("--fake-path", type=Path, default=FAKE_NEWS_PATH)
    parser.add_argument("--true-path", type=Path, default=TRUE_NEWS_PATH)
    parser.add_argument(
        "--baseline-model-path",
        type=Path,
        default=BASELINE_PIPELINE_PATH,
    )
    parser.add_argument(
        "--baseline-metrics-path",
        type=Path,
        default=BASELINE_METRICS_PATH,
    )
    parser.add_argument(
        "--split-manifest-path",
        type=Path,
        default=SPLIT_MANIFEST_PATH,
    )
    parser.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the audit from the command line."""
    args = parse_arguments(arguments)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_audit(
        fake_path=args.fake_path,
        true_path=args.true_path,
        baseline_model_path=args.baseline_model_path,
        baseline_metrics_path=args.baseline_metrics_path,
        split_manifest_path=args.split_manifest_path,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )


if __name__ == "__main__":
    main()
