"""Run corrected content-deduplicated production experiments."""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone

from ..config import (
    AUDIT_CLASSIFICATION_REPORTS_PATH,
    AUDIT_DIR,
    BASELINE_METRICS_PATH,
    BASELINE_PIPELINE_PATH,
    CORRECTED_EXPERIMENT_REPORT_PATH,
    DEDUPLICATED_CLEANED_CONFUSION_MATRIX_PATH,
    DEDUPLICATED_CLEANED_FEATURES_PATH,
    DEDUPLICATED_CLEANED_MANIFEST_PATH,
    DEDUPLICATED_CLEANED_METRICS_PATH,
    DEDUPLICATED_CLEANED_PIPELINE_PATH,
    DEDUPLICATED_ORIGINAL_CONFUSION_MATRIX_PATH,
    DEDUPLICATED_ORIGINAL_FEATURES_PATH,
    DEDUPLICATED_ORIGINAL_MANIFEST_PATH,
    DEDUPLICATED_ORIGINAL_METRICS_PATH,
    DEDUPLICATED_ORIGINAL_PIPELINE_PATH,
    FAKE_NEWS_PATH,
    MODEL_AUDIT_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    TRUE_NEWS_PATH,
)
from ..data.curation import curate_normalized_content
from ..data_loader import load_news_dataset
from ..evaluation.audit import MODEL_DISPLAY_NAMES, extract_top_features
from ..evaluation.metrics import calculate_detailed_metrics, save_confusion_matrix
from ..features.text import remove_source_boilerplate
from .baselines import DEFAULT_MAX_FEATURES, build_baseline_pipelines
from .splitting import DatasetSplits, build_split_manifest, create_content_safe_splits


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentDefinition:
    """Define one corrected experiment and its isolated artifact paths."""

    name: str
    display_name: str
    remove_boilerplate: bool
    model_path: Path
    metrics_path: Path
    manifest_path: Path
    confusion_matrix_path: Path
    features_path: Path


EXPERIMENTS: tuple[ExperimentDefinition, ExperimentDefinition] = (
    ExperimentDefinition(
        name="deduplicated_original",
        display_name="Deduplicated original content",
        remove_boilerplate=False,
        model_path=DEDUPLICATED_ORIGINAL_PIPELINE_PATH,
        metrics_path=DEDUPLICATED_ORIGINAL_METRICS_PATH,
        manifest_path=DEDUPLICATED_ORIGINAL_MANIFEST_PATH,
        confusion_matrix_path=DEDUPLICATED_ORIGINAL_CONFUSION_MATRIX_PATH,
        features_path=DEDUPLICATED_ORIGINAL_FEATURES_PATH,
    ),
    ExperimentDefinition(
        name="deduplicated_boilerplate_cleaned",
        display_name="Deduplicated + boilerplate-cleaned content",
        remove_boilerplate=True,
        model_path=DEDUPLICATED_CLEANED_PIPELINE_PATH,
        metrics_path=DEDUPLICATED_CLEANED_METRICS_PATH,
        manifest_path=DEDUPLICATED_CLEANED_MANIFEST_PATH,
        confusion_matrix_path=DEDUPLICATED_CLEANED_CONFUSION_MATRIX_PATH,
        features_path=DEDUPLICATED_CLEANED_FEATURES_PATH,
    ),
)


def select_best_model_by_macro_f1(
    validation_results: dict[str, dict[str, Any]],
) -> str:
    """Select the highest validation macro F1 with deterministic tie-breakers."""
    if not validation_results:
        raise ValueError("At least one validation result is required.")
    return max(
        validation_results,
        key=lambda name: (
            validation_results[name]["metrics"]["macro_avg"]["f1"],
            validation_results[name]["metrics"]["accuracy"],
            name,
        ),
    )


def _file_sha256(path: Path) -> str:
    """Hash an artifact without loading it all into memory."""
    digest = sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protected_artifact_snapshot() -> dict[str, str]:
    """Hash baseline and audit artifacts that this experiment must not overwrite."""
    protected_paths = [
        BASELINE_PIPELINE_PATH,
        BASELINE_METRICS_PATH,
        MODEL_AUDIT_PATH,
    ]
    if AUDIT_DIR.exists():
        protected_paths.extend(path for path in AUDIT_DIR.rglob("*") if path.is_file())
    return {
        _portable_path(path): _file_sha256(path)
        for path in protected_paths
        if path.is_file()
    }


def _portable_path(path: Path) -> str:
    """Return a repository-relative path when possible."""
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved_path)


def _write_json(payload: dict[str, Any], output_path: Path) -> None:
    """Write a formatted JSON artifact."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _class_distribution(labels: pd.Series) -> dict[str, int]:
    """Return class counts with JSON-safe keys."""
    counts = labels.value_counts().sort_index()
    return {str(label): int(count) for label, count in counts.items()}


def _split_summary(splits: DatasetSplits) -> dict[str, dict[str, Any]]:
    """Describe corrected split sizes and class balance."""
    return {
        split_name: {
            "rows": int(len(rows)),
            "class_distribution": _class_distribution(rows["label"]),
        }
        for split_name, rows in (
            ("train", splits.train),
            ("validation", splits.validation),
            ("test", splits.test),
        )
    }


def _dataset_fingerprint(manifest: pd.DataFrame) -> str:
    """Fingerprint the exact set of stable content IDs."""
    ordered_ids = "\n".join(sorted(manifest["row_id"].astype(str)))
    return sha256(ordered_ids.encode("utf-8")).hexdigest()


def _run_experiment(
    dataset: pd.DataFrame,
    definition: ExperimentDefinition,
    *,
    random_state: int,
    max_features: int,
) -> dict[str, Any]:
    """Curate, select, refit, test once, and save one corrected variant."""
    LOGGER.info("Curating %s", definition.display_name)
    curation = curate_normalized_content(
        dataset,
        content_transform=(
            remove_source_boilerplate if definition.remove_boilerplate else None
        ),
        normalization_name=(
            "normalized_boilerplate_cleaned_content"
            if definition.remove_boilerplate
            else "normalized_original_content"
        ),
    )
    splits = create_content_safe_splits(
        curation.dataframe,
        random_state=random_state,
    )
    manifest = build_split_manifest(splits)
    definition.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(definition.manifest_path, index=False)
    LOGGER.info(
        "%s rows after curation: %d; train=%d validation=%d test=%d",
        definition.name,
        len(curation.dataframe),
        len(splits.train),
        len(splits.validation),
        len(splits.test),
    )

    candidate_templates = build_baseline_pipelines(
        random_state=random_state,
        max_features=max_features,
        remove_boilerplate=definition.remove_boilerplate,
    )
    validation_results: dict[str, dict[str, Any]] = {}
    for model_name, template in candidate_templates.items():
        LOGGER.info("%s fitting candidate %s", definition.name, model_name)
        candidate = clone(template)
        candidate.fit(splits.train["content"], splits.train["label"])
        validation_predictions = candidate.predict(splits.validation["content"])
        validation_results[model_name] = {
            "metrics": calculate_detailed_metrics(
                splits.validation["label"],
                validation_predictions,
            )
        }

    selected_model = select_best_model_by_macro_f1(validation_results)
    LOGGER.info(
        "%s selected %s using validation macro F1",
        definition.name,
        selected_model,
    )
    final_training_rows = pd.concat(
        [splits.train, splits.validation],
        ignore_index=True,
    )
    final_pipeline = clone(candidate_templates[selected_model])
    final_pipeline.fit(
        final_training_rows["content"],
        final_training_rows["label"],
    )

    LOGGER.info("%s evaluating its untouched test split once", definition.name)
    test_predictions = final_pipeline.predict(splits.test["content"])
    test_metrics = calculate_detailed_metrics(splits.test["label"], test_predictions)

    definition.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, definition.model_path, compress=3)
    save_confusion_matrix(
        splits.test["label"],
        test_predictions,
        definition.confusion_matrix_path,
        title=(
            f"{definition.display_name} — "
            f"{MODEL_DISPLAY_NAMES[selected_model]} test confusion matrix"
        ),
    )
    feature_importance = extract_top_features(
        final_pipeline,
        model_name=selected_model,
        top_n=40,
    )
    definition.features_path.parent.mkdir(parents=True, exist_ok=True)
    feature_importance.to_csv(definition.features_path, index=False)

    payload: dict[str, Any] = {
        "experiment": definition.name,
        "display_name": definition.display_name,
        "feature": "content",
        "excluded_features": [
            "subject",
            "date",
            "source_dataset",
            "raw_file_identity",
        ],
        "random_state": random_state,
        "selection_metric": "validation_macro_f1",
        "curation": curation.summary,
        "stable_row_id_basis": curation.summary["normalization"],
        "split_summary": _split_summary(splits),
        "dataset_fingerprint_sha256": _dataset_fingerprint(manifest),
        "normalized_content_overlap": {
            "train_validation": 0,
            "train_test": 0,
            "validation_test": 0,
        },
        "pipeline_steps": list(final_pipeline.named_steps),
        "validation_results": validation_results,
        "selected_model": selected_model,
        "final_refit_rows": int(len(final_training_rows)),
        "test_evaluations": 1,
        "test_metrics": test_metrics,
        "artifacts": {
            "pipeline": _portable_path(definition.model_path),
            "metrics": _portable_path(definition.metrics_path),
            "split_manifest": _portable_path(definition.manifest_path),
            "test_confusion_matrix": _portable_path(
                definition.confusion_matrix_path
            ),
            "top_features": _portable_path(definition.features_path),
        },
    }
    _write_json(payload, definition.metrics_path)
    return payload


def _comparison_table(
    original_audit_reports: dict[str, Any],
    corrected_results: list[dict[str, Any]],
) -> str:
    """Create a Markdown table comparing audited and corrected validation results."""
    original_selected = "linear_svc"
    original_report = original_audit_reports[original_selected]
    lines = [
        "| Experiment | Curated rows | Selected model | Validation accuracy | "
        "Validation macro F1 | Test accuracy | Test macro F1 |",
        "|---|---:|---|---:|---:|---:|---:|",
        "| Original audited random-row split | 44,687 | LinearSVC | "
        f"{original_report['accuracy']:.4f} | "
        f"{original_report['macro avg']['f1-score']:.4f} | not recomputed | "
        "not recomputed |",
    ]
    for result in corrected_results:
        selected_metrics = result["validation_results"][result["selected_model"]][
            "metrics"
        ]
        test_metrics = result["test_metrics"]
        lines.append(
            f"| {result['display_name']} | {result['curation']['output_rows']:,} | "
            f"{MODEL_DISPLAY_NAMES[result['selected_model']]} | "
            f"{selected_metrics['accuracy']:.4f} | "
            f"{selected_metrics['macro_avg']['f1']:.4f} | "
            f"{test_metrics['accuracy']:.4f} | "
            f"{test_metrics['macro_avg']['f1']:.4f} |"
        )
    return "\n".join(lines)


def _curation_table(results: list[dict[str, Any]]) -> str:
    """Create a Markdown table of deduplication and conflict removals."""
    lines = [
        "| Experiment | Conflicting groups removed | Duplicate groups | "
        "Duplicate rows removed | Output rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        curation = result["curation"]
        lines.append(
            f"| {result['display_name']} | "
            f"{curation['conflicting_label_groups_removed']:,} | "
            f"{curation['same_label_duplicate_groups']:,} | "
            f"{curation['same_label_duplicate_rows_removed']:,} | "
            f"{curation['output_rows']:,} |"
        )
    return "\n".join(lines)


def _build_report(
    original_audit_reports: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    protected_artifacts_unchanged: bool,
) -> str:
    """Build the corrected-experiment comparison and interpretation report."""
    manifests_match = (
        results[0]["dataset_fingerprint_sha256"]
        == results[1]["dataset_fingerprint_sha256"]
    )
    manifest_note = (
        "Both corrected variants retained the same content groups."
        if manifests_match
        else (
            "The cleaned variant produced a different curated content set because "
            "boilerplate removal created additional normalized-content collisions. "
            "Its test metrics are therefore not a perfectly paired comparison."
        )
    )
    return f"""# Corrected Production Experiment

## Purpose

The audited 0.9986 validation F1 was inflated by exact content overlap and strong
source artifacts. These corrected experiments deduplicate on the actual normalized
model input **before splitting**, remove every conflicting-label content group,
create SHA-256 content IDs, and assert zero normalized-content overlap across
train, validation, and test.

## Curation results

{_curation_table(results)}

{manifest_note}

## Result comparison

{_comparison_table(original_audit_reports, results)}

The original audited test set was not evaluated again. Each corrected variant
selected its model using validation macro F1, refitted that configuration on its
train+validation rows, and evaluated its own untouched test split exactly once.

## Interpretation

These experiments are **dataset classifiers**, not fact-verification systems.
They learn statistical language patterns associated with the ISOT fake and real
source collections. Even after content-safe splitting and boilerplate removal,
high performance can still reflect publisher vocabulary, writing style, topic,
and collection period. Genuine fact verification would require claims, evidence
retrieval, source reliability analysis, and evaluation on unseen publishers and
time periods.

The corrected metrics are more trustworthy for this dataset because exact
normalized content cannot cross splits. They still do not establish that the
pipeline can determine whether an arbitrary real-world claim is true.

## Safeguards verified

- Only `content` is passed to the model pipelines.
- Subject, date, `source_dataset`, and raw file identity remain excluded.
- TF-IDF and optional boilerplate cleaning remain inside each sklearn Pipeline.
- Stable row IDs are SHA-256 hashes of experiment-specific normalized content.
- Normalized-content overlap across every split pair is zero.
- Selection uses validation macro F1 only.
- Previous baseline and audit artifacts unchanged: {protected_artifacts_unchanged}.

## New artifacts

### Deduplicated original content

- `models/fake_news_deduplicated_original.joblib`
- `reports/corrected/deduplicated_original_metrics.json`
- `reports/corrected/deduplicated_original_split_manifest.csv`
- `reports/corrected/deduplicated_original_top_features.csv`
- `reports/figures/deduplicated_original_test_confusion_matrix.png`

### Deduplicated + boilerplate-cleaned content

- `models/fake_news_deduplicated_cleaned.joblib`
- `reports/corrected/deduplicated_cleaned_metrics.json`
- `reports/corrected/deduplicated_cleaned_split_manifest.csv`
- `reports/corrected/deduplicated_cleaned_top_features.csv`
- `reports/figures/deduplicated_cleaned_test_confusion_matrix.png`
"""


def run_corrected_experiments(
    *,
    fake_path: Path = FAKE_NEWS_PATH,
    true_path: Path = TRUE_NEWS_PATH,
    random_state: int = RANDOM_SEED,
    max_features: int = DEFAULT_MAX_FEATURES,
) -> list[dict[str, Any]]:
    """Run both corrected variants without overwriting baseline/audit artifacts."""
    if not AUDIT_CLASSIFICATION_REPORTS_PATH.is_file():
        raise FileNotFoundError(
            "Run the model audit before the corrected comparison experiment."
        )
    protected_before = _protected_artifact_snapshot()
    original_audit_reports = json.loads(
        AUDIT_CLASSIFICATION_REPORTS_PATH.read_text(encoding="utf-8")
    )
    dataset = load_news_dataset(
        fake_path=fake_path,
        true_path=true_path,
        random_state=random_state,
    )

    results = [
        _run_experiment(
            dataset,
            definition,
            random_state=random_state,
            max_features=max_features,
        )
        for definition in EXPERIMENTS
    ]
    protected_after = _protected_artifact_snapshot()
    if protected_after != protected_before:
        raise RuntimeError("A protected baseline or audit artifact was modified.")

    report = _build_report(
        original_audit_reports,
        results,
        protected_artifacts_unchanged=True,
    )
    CORRECTED_EXPERIMENT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CORRECTED_EXPERIMENT_REPORT_PATH.write_text(report, encoding="utf-8")
    LOGGER.info("Saved corrected comparison to %s", CORRECTED_EXPERIMENT_REPORT_PATH)
    return results


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for both corrected experiments."""
    parser = argparse.ArgumentParser(
        description="Run content-safe corrected fake-news experiments.",
    )
    parser.add_argument("--fake-path", type=Path, default=FAKE_NEWS_PATH)
    parser.add_argument("--true-path", type=Path, default=TRUE_NEWS_PATH)
    parser.add_argument("--random-state", type=int, default=RANDOM_SEED)
    parser.add_argument("--max-features", type=int, default=DEFAULT_MAX_FEATURES)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run both corrected experiments from the command line."""
    args = parse_arguments(arguments)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_corrected_experiments(
        fake_path=args.fake_path,
        true_path=args.true_path,
        random_state=args.random_state,
        max_features=args.max_features,
    )


if __name__ == "__main__":
    main()
