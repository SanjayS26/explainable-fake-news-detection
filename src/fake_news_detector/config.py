"""Central configuration for project paths and reproducibility settings."""

from pathlib import Path


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

FAKE_NEWS_PATH: Path = RAW_DATA_DIR / "Fake.csv"
TRUE_NEWS_PATH: Path = RAW_DATA_DIR / "True.csv"

MODEL_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

BASELINE_PIPELINE_PATH: Path = MODEL_DIR / "fake_news_pipeline.joblib"
BASELINE_METRICS_PATH: Path = REPORTS_DIR / "baseline_metrics.json"
SPLIT_MANIFEST_PATH: Path = REPORTS_DIR / "baseline_split_manifest.csv"
TEST_CONFUSION_MATRIX_PATH: Path = FIGURES_DIR / "test_confusion_matrix.png"

AUDIT_DIR: Path = REPORTS_DIR / "audit"
MODEL_AUDIT_PATH: Path = REPORTS_DIR / "model_audit.md"
AUDIT_JSON_PATH: Path = AUDIT_DIR / "model_audit.json"
AUDIT_CLASSIFICATION_REPORTS_PATH: Path = (
    AUDIT_DIR / "validation_classification_reports.json"
)
AUDIT_ABLATIONS_PATH: Path = AUDIT_DIR / "ablation_results.csv"
AUDIT_CLEANING_COMPARISON_PATH: Path = AUDIT_DIR / "cleaning_comparison.csv"
AUDIT_LOGISTIC_FEATURES_PATH: Path = AUDIT_DIR / "logistic_regression_top_features.csv"
AUDIT_SVC_FEATURES_PATH: Path = AUDIT_DIR / "linear_svc_top_features.csv"
AUDIT_SUSPICIOUS_FEATURES_PATH: Path = AUDIT_DIR / "suspicious_top_features.csv"
AUDIT_SOURCE_PREVALENCE_PATH: Path = AUDIT_DIR / "source_pattern_prevalence.csv"
AUDIT_EXACT_DUPLICATES_PATH: Path = AUDIT_DIR / "exact_content_duplicates.csv"
AUDIT_NEAR_DUPLICATES_PATH: Path = AUDIT_DIR / "near_duplicate_pairs.csv"
AUDIT_VALIDATION_CONFUSION_MATRICES_PATH: Path = (
    FIGURES_DIR / "audit_validation_confusion_matrices.png"
)

CORRECTED_DIR: Path = REPORTS_DIR / "corrected"
CORRECTED_EXPERIMENT_REPORT_PATH: Path = REPORTS_DIR / "corrected_experiment.md"

DEDUPLICATED_ORIGINAL_PIPELINE_PATH: Path = (
    MODEL_DIR / "fake_news_deduplicated_original.joblib"
)
DEDUPLICATED_ORIGINAL_METRICS_PATH: Path = (
    CORRECTED_DIR / "deduplicated_original_metrics.json"
)
DEDUPLICATED_ORIGINAL_MANIFEST_PATH: Path = (
    CORRECTED_DIR / "deduplicated_original_split_manifest.csv"
)
DEDUPLICATED_ORIGINAL_CONFUSION_MATRIX_PATH: Path = (
    FIGURES_DIR / "deduplicated_original_test_confusion_matrix.png"
)
DEDUPLICATED_ORIGINAL_FEATURES_PATH: Path = (
    CORRECTED_DIR / "deduplicated_original_top_features.csv"
)

DEDUPLICATED_CLEANED_PIPELINE_PATH: Path = (
    MODEL_DIR / "fake_news_deduplicated_cleaned.joblib"
)
DEDUPLICATED_CLEANED_METRICS_PATH: Path = (
    CORRECTED_DIR / "deduplicated_cleaned_metrics.json"
)
DEDUPLICATED_CLEANED_MANIFEST_PATH: Path = (
    CORRECTED_DIR / "deduplicated_cleaned_split_manifest.csv"
)
DEDUPLICATED_CLEANED_CONFUSION_MATRIX_PATH: Path = (
    FIGURES_DIR / "deduplicated_cleaned_test_confusion_matrix.png"
)
DEDUPLICATED_CLEANED_FEATURES_PATH: Path = (
    CORRECTED_DIR / "deduplicated_cleaned_top_features.csv"
)

# The production predictor uses the corrected, content-deduplicated experiment
# with source-boilerplate cleaning serialized inside the sklearn Pipeline.
PREDICTION_PIPELINE_PATH: Path = DEDUPLICATED_CLEANED_PIPELINE_PATH

RANDOM_SEED: int = 42

TRAIN_RATIO: float = 0.70
VALIDATION_RATIO: float = 0.15
TEST_RATIO: float = 0.15
