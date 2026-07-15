# Baseline Model Audit

## Executive conclusion

The 0.9986 validation F1 is reproducible and the audit found no evidence that TF-IDF was fitted on validation data or that the test set influenced selection. However, it should **not** be interpreted as genuine, source-independent fake-news detection. The dominant evidence indicates that performance is primarily driven by ISOT publisher, wire-service, formatting, and collection artifacts. The classifier is highly accurate within this dataset, but external-source validation is required before claiming generalization.

No new test predictions were generated during this audit. The existing test set
and saved model were treated as read-only.

## Leakage-control verification

- Candidate pipelines used steps `['tfidf', 'classifier']`.
- Each candidate TF-IDF vocabulary was fitted on exactly
  **31,280 training rows** and validation rows
  were used only by `predict` and metric functions.
- Model selection was recomputed exclusively from validation F1 and selected
  **linear_svc**, matching the saved training report.
- The saved final pipeline contains `['tfidf', 'classifier']`.
  Its TF-IDF was appropriately refitted on train+validation only after selection.
- The saved pipeline SHA-256 was unchanged:
  `9603cd9d6d7f712d417746f068f2614f9dc79f149fc208638c9c625637e9a935`.
- The saved split manifest was reproduced exactly from `random_state=42`.

## Validation baseline results

| Experiment | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| logistic_regression | 0.9915 | 0.9887 | 0.9934 | 0.9911 |
| multinomial_nb | 0.9606 | 0.9611 | 0.9557 | 0.9584 |
| linear_svc | 0.9987 | 0.9987 | 0.9984 | 0.9986 |

### Per-class report for the selected model

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Fake | 0.9986 | 0.9989 | 0.9987 | 3,521 |
| Real | 0.9987 | 0.9984 | 0.9986 | 3,182 |

All three per-model classification reports are saved in
`reports/audit/validation_classification_reports.json`. Their aligned confusion
matrices are saved in `reports/figures/audit_validation_confusion_matrices.png`.

## Feature and source-artifact evidence

Top-40 coefficient tables were generated separately for LogisticRegression and
LinearSVC. **59 feature/category matches** were flagged
as potential source, dateline, location, formatting, or boilerplate signals.
Examples include: `reuters`, `said`, `video`, `washington reuters`, `read`, `image`, `featured image`, `featured`, `washington`, `watch`, `reuters president`, `com`, `getty images`, `said statement`, `told reuters`, `images`, `twitter com`, `pic`, `pic twitter`, `comment`.

Source-pattern prevalence on train+validation rows:

| Pattern | Fake | Real |
|---|---:|---:|
| editing_credit | 0.00% | 1.40% |
| photo_or_image_credit | 37.23% | 0.00% |
| publisher_name | 13.62% | 99.81% |
| reporting_credit | 0.05% | 1.34% |
| reuters_dateline | 0.00% | 99.22% |
| reuters_location_dateline | 0.01% | 47.94% |
| reuters_token | 1.36% | 99.81% |
| social_media_formatting | 30.58% | 11.24% |
| video_headline_format | 51.65% | 4.89% |
| web_boilerplate | 10.99% | 1.04% |

These patterns are not equivalent to truthfulness. Their class imbalance shows
that the models can identify how the two source collections were written and
formatted.

## Duplicate-content checks

- Exact duplicate-content groups before splitting: **5,112**
- Extra exact-content rows: **5,584**
- Exact groups crossing train and validation: **1,197**
- Validation rows with an exact training-content match: **1,225**
- Non-exact validation/training matches at cosine similarity ≥ 0.90: **83**
- Non-exact matches at cosine similarity ≥ 0.99: **47**

Near-duplicate search used the training-fitted TF-IDF representation and sparse
nearest-neighbor cosine distance. The test split was excluded from this search.

## Content ablations

| Experiment | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| title_only | 0.9530 | 0.9478 | 0.9535 | 0.9507 |
| text_only | 0.9984 | 0.9981 | 0.9984 | 0.9983 |
| title_plus_text | 0.9987 | 0.9987 | 0.9984 | 0.9986 |

Strong title-only performance is especially suspicious because headlines carry
publisher-specific capitalization, punctuation, and phrases such as “WATCH” or
“VIDEO”. Text-only performance shows that body boilerplate also contributes.

## Optional source-cleaning experiment

| Experiment | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| original_title_plus_text | 0.9987 | 0.9987 | 0.9984 | 0.9986 |
| boilerplate_cleaned_title_plus_text | 0.9942 | 0.9943 | 0.9934 | 0.9939 |

Removing conservative Reuters datelines and obvious source credits changed
validation F1 by **-0.0047**. This cleaning is intentionally kept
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
