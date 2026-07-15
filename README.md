# Explainable Fake News Detection using NLP and Machine Learning

A placement-ready, end-to-end machine-learning project for classifying news as fake or real using the ISOT Fake News dataset. The project will emphasize reproducible NLP experiments, leakage-safe evaluation, shared training/inference preprocessing, and understandable model explanations.

## Current status

The repository contains a validated dataset loader, exploratory analysis,
leakage-safe baseline and corrected experiments, production inference, local
LinearSVC explanations, and a Streamlit portfolio application.

## Dataset

Place the original ISOT files at:

- `data/raw/Fake.csv`
- `data/raw/True.csv`

Both files are expected to contain `title`, `text`, `subject`, and `date` columns. Raw data is treated as read-only and is excluded from Git.

## Setup

Python 3.11 is required.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the available checks from the project root:

```bash
python -m pytest
python -m compileall src tests
ruff check .
```

Inspect the raw dataset and print its shapes, missing values, duplicates, class
distribution, columns, and five reproducible sample rows:

```bash
python -m src.fake_news_detector.inspect_data
```

Train and compare the baseline TF-IDF pipelines:

```bash
python -m src.fake_news_detector.modeling.train
```

The command selects on validation F1, refits the selected configuration on the
combined train and validation rows, evaluates once on the untouched test set,
and creates:

- `models/fake_news_pipeline.joblib`
- `reports/baseline_metrics.json`
- `reports/baseline_split_manifest.csv`
- `reports/figures/test_confusion_matrix.png`

Audit the unusually strong baseline using train and validation data only:

```bash
python -m src.fake_news_detector.modeling.audit
```

The audit does not generate new test predictions or overwrite the saved model.
Its main findings are written to `reports/model_audit.md` with machine-readable
tables under `reports/audit/`.

Run the two normalized-content-deduplicated corrected experiments:

```bash
python -m src.fake_news_detector.modeling.corrected_experiment
```

This writes separate original-content and boilerplate-cleaned pipelines without
overwriting the earlier baseline or audit artifacts. The comparison is saved to
`reports/corrected_experiment.md`.

Run a production prediction with the corrected boilerplate-cleaned LinearSVC
pipeline:

```bash
python -m src.fake_news_detector.prediction \
  --title "Article title" \
  --text "Full article body"
```

The output includes the numeric label, Fake/Real class, raw LinearSVC decision
score, qualitative decision strength, and the article terms with the strongest
local contributions toward Fake and Real. The signed score and term
contributions explain the model's dataset-classification decision; they are not
probabilities, confidence percentages, or proof of factual truth. Only load
trusted joblib artifacts created by this project.

## Streamlit application

Install the project dependencies in the activated Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
```

Launch the application from the project root:

```bash
streamlit run app/streamlit_app.py
```

Application features include:

- title and article-body inputs with Analyse and Clear controls;
- Fake/Real prediction, raw LinearSVC decision score, and qualitative strength;
- signed article-local term contributions toward Fake and Real;
- corrected experiment metrics loaded from the machine-readable report;
- concise model-audit findings and deployment limitations;
- cached model loading with no training performed by the application.

### Application screenshots

![Fake news prediction application](docs/images/prediction-result.png)


![Real news prediction application](docs/images/prediction-result1.png)

## Project layout

- `src/fake_news_detector/`: reusable application and ML code
- `data/raw/`: immutable source CSV files
- `data/processed/`: generated datasets (not committed)
- `models/`: serialized joblib pipelines (not committed)
- `app/`: Streamlit application and UI-independent presentation helpers
- `notebooks/`: exploratory work
- `reports/figures/`: generated evaluation visuals
- `tests/`: automated tests
