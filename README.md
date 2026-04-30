# Grievance Analysis and Urgency Routing

This project builds a reproducible machine learning workflow for civic grievance analysis. It uses a 100,000-row grievance dataset to clean complaint text, explore service patterns, classify the responsible department, classify complaint sentiment, and convert sentiment output into an operational urgency queue.

The implementation currently covers Week 1, Week 2, and Week 3 milestones.

## Current Status

| Week | Focus | Main Output |
| --- | --- | --- |
| Week 1 | Data cleaning, exploratory analysis, and text preprocessing | Cleaned dataset, EDA notebook, metrics, and figures |
| Week 2 | Department classification | Saved department model and evaluation reports |
| Week 3 | Sentiment classification and urgency scoring | Saved sentiment model, urgency queue, and evaluation reports |

## Dataset

The raw dataset is `real_grievance_v2.csv`.

Week 1 creates `data/processed/grievances_week1_cleaned.csv` with reusable text features:

| Metric | Value |
| --- | ---: |
| Raw rows | 100,000 |
| Raw columns | 16 |
| Processed columns | 19 |
| Date range | 2023-01-01 to 2023-12-31 |
| Duplicate complaint texts | 78,334 |
| Unique complaint texts | 21,666 |
| Pending complaints without closed date | 5,477 |

Key Week 1 findings:

- `Roads` is the busiest department with `28,263` complaints.
- `Ahmedabad` has the highest city volume with `33,749` complaints.
- `Mobile App` is the leading channel with `34,743` submissions.
- `Negative` sentiment is the largest sentiment group with `44,905` rows.
- `Critical` sentiment appears in `15,120` rows, so Week 3 tracks critical recall carefully.
- Duplicate text is a major modeling risk, so Week 2 and Week 3 use grouped splitting by exact complaint text.

## Project Structure

```text
.
|-- real_grievance_v2.csv
|-- week1.ipynb
|-- week2_department_modeling.ipynb
|-- week3_sentiment_modeling.ipynb
|-- data/
|   `-- processed/grievances_week1_cleaned.csv
|-- docs/
|   |-- week1_metrics.json
|   |-- week1_summary.md
|   |-- week2_metrics.json
|   |-- week2_summary.md
|   |-- week3_metrics.json
|   `-- week3_summary.md
|-- models/
|   |-- department_pipeline.joblib
|   |-- department_metadata.json
|   |-- sentiment_pipeline.joblib
|   `-- sentiment_metadata.json
|-- reports/
|   |-- figures/
|   `-- metrics/
|-- scripts/
|   |-- build_week1_artifacts.py
|   |-- build_week2_artifacts.py
|   `-- build_week3_artifacts.py
|-- src/
|   |-- data_prep.py
|   |-- inference.py
|   |-- train_department.py
|   |-- train_sentiment.py
|   `-- urgency.py
`-- tests/
    |-- test_week1_week2.py
    `-- test_week3.py
```

## Setup

Create and activate a Python environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pandas scikit-learn nltk joblib matplotlib seaborn wordcloud nbformat nbconvert ipykernel
```

The Week 1 text cleaner can use NLTK WordNet when available. If WordNet is not installed, the project falls back to an offline-safe rule-based lemmatizer, so the notebooks and tests still run.

## Reproduce Artifacts

Run the scripts in order from the project root:

```powershell
python scripts/build_week1_artifacts.py
python scripts/build_week2_artifacts.py
python scripts/build_week3_artifacts.py
```

These scripts regenerate the notebooks, metric files, figures, summaries, and saved model artifacts.

You can also run only the model training pipelines:

```powershell
python -m src.train_department
python -m src.train_sentiment
```

## Week 1: Cleaning and EDA

Week 1 prepares the data for modeling and documents the major patterns in the grievance dataset.

Implemented outputs:

- Executed notebook: `week1.ipynb`
- Processed dataset: `data/processed/grievances_week1_cleaned.csv`
- Metrics summary: `docs/week1_metrics.json`
- Written summary: `docs/week1_summary.md`
- Figures in `reports/figures/` for distribution, n-grams, resolution time, and word clouds

The preprocessing keeps important negation tokens such as `no`, `not`, and `never`, removes common stopwords, normalizes text, and creates `clean_text`, `text_word_count`, and `clean_word_count`.

## Week 2: Department Classification

Week 2 trains a department routing model from the cleaned complaint text. The split is grouped by original complaint `text` so duplicate complaints do not leak between train and test.

| Metric | Value |
| --- | ---: |
| Deduplicated training rows | 21,666 |
| Train rows | 17,332 |
| Test rows | 4,334 |
| Best model | TF-IDF Word (1-2 grams) + Logistic Regression |
| Grouped CV macro F1 | 1.0000 |
| Held-out test macro F1 | 1.0000 |
| Misclassified test rows | 0 |

Implemented outputs:

- Executed notebook: `week2_department_modeling.ipynb`
- Model artifact: `models/department_pipeline.joblib`
- Model metadata: `models/department_metadata.json`
- Reports in `reports/metrics/week2_*`
- Figures in `reports/figures/week2_*`

## Week 3: Sentiment and Urgency

Week 3 trains a sentiment classifier and adds an explainable urgency score. Like Week 2, it uses grouped splitting by complaint `text` to reduce duplicate-text leakage.

| Metric | Value |
| --- | ---: |
| Deduplicated training rows | 21,666 |
| Train rows | 17,332 |
| Test rows | 4,334 |
| Best model | TF-IDF Word (1-2 grams) + Logistic Regression |
| Grouped CV macro F1 | 1.0000 |
| Held-out test macro F1 | 1.0000 |
| Critical recall | 1.0000 |
| Critical false negatives | 0 |
| Mean urgency score | 63.55 |
| Max urgency score | 100 |

Implemented outputs:

- Executed notebook: `week3_sentiment_modeling.ipynb`
- Model artifact: `models/sentiment_pipeline.joblib`
- Model metadata: `models/sentiment_metadata.json`
- Reports in `reports/metrics/week3_*`
- Figures in `reports/figures/week3_*`

Urgency scoring lives in `src/urgency.py`. It combines sentiment probabilities with sentiment-specific floors and capped boosts for explicit hazard language such as `fire`, `electric shock`, `collapsed`, `ambulance`, `emergency`, `flood`, `unsafe`, and `dengue`.

Urgency queues:

| Queue | Score Range |
| --- | --- |
| `low` | 0-24 |
| `medium` | 25-49 |
| `high` | 50-74 |
| `immediate` | 75-100 |

## Inference Usage

Use `src.inference` to load the saved models and score new complaint text:

```python
from src.inference import predict_department, predict_sentiment

text = "Transformer blasted near the junction and wires are sparking. Send emergency team urgently."

department = predict_department(text)
sentiment = predict_sentiment(text)

print(department["predicted_department"])
print(sentiment["predicted_sentiment"])
print(sentiment["urgency_score"], sentiment["urgency_queue"])
```

`predict_department()` returns the cleaned text, predicted department, and class confidence scores when available.

`predict_sentiment()` returns the cleaned text, predicted sentiment, class confidence scores, urgency score, urgency queue, hazard boost, and matched hazard terms.

## Testing

Run all milestone tests:

```powershell
python -m unittest tests.test_week1_week2 tests.test_week3 -v
```

Run Week 3 only:

```powershell
python -m unittest tests.test_week3 -v
```

The tests verify required artifacts, grouped train/test splitting, saved model metadata, executed notebooks, report consistency, inference behavior, and urgency scoring behavior.

## Important Caveat

The Week 2 and Week 3 scores are perfect because the dataset is highly templated and many complaints share repeated language. The implementation handles duplicate-text leakage with grouped splitting, but the reported metrics may still overestimate performance on messier real-world complaints.

Treat the current models as reproducible milestone baselines and integration-ready artifacts, not as final production accuracy estimates.

## Recommended Next Steps

- Add a `requirements.txt` or `pyproject.toml` so setup is fully pinned.
- Add an API layer that exposes department, sentiment, and urgency predictions.
- Evaluate on a less templated validation set before making operational claims.
- Add monitoring for low-confidence predictions and high-urgency complaints.
