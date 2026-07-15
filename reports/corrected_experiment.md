# Corrected Production Experiment

## Purpose

The audited 0.9986 validation F1 was inflated by exact content overlap and strong
source artifacts. These corrected experiments deduplicate on the actual normalized
model input **before splitting**, remove every conflicting-label content group,
create SHA-256 content IDs, and assert zero normalized-content overlap across
train, validation, and test.

## Curation results

| Experiment | Conflicting groups removed | Duplicate groups | Duplicate rows removed | Output rows |
|---|---:|---:|---:|---:|
| Deduplicated original content | 0 | 5,114 | 5,587 | 39,100 |
| Deduplicated + boilerplate-cleaned content | 0 | 5,115 | 5,588 | 39,099 |

The cleaned variant produced a different curated content set because boilerplate removal created additional normalized-content collisions. Its test metrics are therefore not a perfectly paired comparison.

## Result comparison

| Experiment | Curated rows | Selected model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---|---:|---:|---:|---:|
| Original audited random-row split | 44,687 | LinearSVC | 0.9987 | 0.9987 | not recomputed | not recomputed |
| Deduplicated original content | 39,100 | LinearSVC | 0.9949 | 0.9948 | 0.9949 | 0.9948 |
| Deduplicated + boilerplate-cleaned content | 39,099 | LinearSVC | 0.9916 | 0.9916 | 0.9913 | 0.9912 |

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
- Previous baseline and audit artifacts unchanged: True.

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
