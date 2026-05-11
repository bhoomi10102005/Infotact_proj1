# Grievance Analysis and Urgency Routing

This project builds a reproducible machine learning workflow for civic grievance analysis. It cleans complaint text, explores complaint patterns, predicts the responsible department, predicts sentiment, assigns an urgency score, and exposes the final prediction flow through FastAPI and Streamlit.

## Current Status

| Week | Focus | Main Output |
| --- | --- | --- |
| Week 1 | Cleaning, preprocessing, and EDA | Cleaned dataset, notebook, figures, and metrics |
| Week 2 | Department classification | Saved department model and evaluation reports |
| Week 3 | Sentiment classification and urgency scoring | Saved sentiment model, urgency queue, and reports |
| Week 4 | API, Streamlit UI, tests, and final package | FastAPI app, Streamlit demo, final metrics, and sample predictions |

## Project Structure

```text
.
|-- api/
|   |-- main.py
|   `-- schemas.py
|-- data/
|   `-- processed/grievances_week1_cleaned.csv
|-- docs/
|   |-- week1_metrics.json
|   |-- week2_metrics.json
|   `-- week3_metrics.json
|-- models/
|   |-- department_pipeline.joblib
|   `-- sentiment_pipeline.joblib
|-- reports/
|   |-- figures/
|   `-- metrics/
|-- scripts/
|   |-- build_week1_artifacts.py
|   |-- build_week2_artifacts.py
|   |-- build_week3_artifacts.py
|   `-- build_final_evaluation_package.py
|-- src/
|   |-- data_prep.py
|   |-- inference.py
|   |-- train_department.py
|   |-- train_sentiment.py
|   `-- urgency.py
|-- tests/
|-- ui/
|   `-- streamlit_app.py
|-- README.md
|-- requirements.txt
`-- real_grievance_v2.csv
```

## Setup

Create and activate a Python environment from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The text cleaner can use NLTK WordNet when available. If WordNet is not installed, the project falls back to an offline-safe lemmatizer, so the scripts and tests still run.

## Rebuild Artifacts

Run the milestone builders in order:

```powershell
python scripts/build_week1_artifacts.py
python scripts/build_week2_artifacts.py
python scripts/build_week3_artifacts.py
python scripts/build_final_evaluation_package.py
```

These commands regenerate notebooks, processed data, model artifacts, figures, metrics, summaries, final sample predictions, and the final limitations package.

Model-only training commands:

```powershell
python -m src.train_department
python -m src.train_sentiment
```

## Inference Usage

Use the combined helper for local Python inference:

```python
from src.inference import predict_complaint

text = "Transformer blasted near the junction and wires are sparking. Send emergency team urgently."
prediction = predict_complaint(text)

print(prediction["predicted_department"])
print(prediction["predicted_sentiment"])
print(prediction["urgency_score"], prediction["urgency_queue"])
```

The combined response includes raw text, cleaned text, department prediction, department scores, sentiment prediction, sentiment scores, urgency score, urgency queue, hazard boost, and matched hazard terms.

## FastAPI

Start the API:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open the interactive docs:

```text
http://127.0.0.1:8000/docs
```

Health check:

```powershell
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8000/health
```

Single prediction payload:

```json
{
  "text": "Power outage and electric wires are sparking near the junction. Residents report fire risk and need emergency repair."
}
```

Example request:

```powershell
$body = @{
  text = "Power outage and electric wires are sparking near the junction. Residents report fire risk and need emergency repair."
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

Batch prediction payload:

```json
{
  "complaints": [
    { "text": "There is no water supply in our colony since morning." },
    { "text": "Garbage has not been collected near the market for 3 days." }
  ]
}
```

## Streamlit UI

Start the demo UI:

```powershell
python -m streamlit run ui/streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

The UI provides example complaint buttons, a complaint text area, a primary prediction button, department and sentiment confidence displays, urgency highlighting, hazard terms, and compact confidence charts.

## Testing

Run the Week 4 serving and final-package tests:

```powershell
python -m unittest tests.test_inference tests.test_api tests.test_streamlit_ui tests.test_week4_e2e tests.test_final_evaluation_package -v
```

Run all milestone tests:

```powershell
python -m unittest tests.test_week1_week2 tests.test_week3 tests.test_inference tests.test_api tests.test_streamlit_ui tests.test_week4_e2e tests.test_final_evaluation_package -v
```

## Final Evaluation Package

Final files are kept under `reports/metrics/`:

- `final_department_classification_report.csv`
- `final_department_confusion_matrix.csv`
- `final_sentiment_classification_report.csv`
- `final_sentiment_confusion_matrix.csv`
- `final_sample_predictions.csv`
- `final_model_limitations.md`
- `final_evaluation_manifest.json`

Confusion matrix figures are under `reports/figures/`:

- `week2_department_confusion_matrix.png`
- `week3_sentiment_confusion_matrix.png`

## Important Limitations

- Duplicate complaint text is common. Grouped splitting reduces leakage, but repeated templates can still inflate metrics.
- The dataset is highly templated, so real-world performance may be lower on messy or multilingual complaints.
- `priority` is noisy and is not used as a supervised urgency target.
- The urgency score is decision support, not a verified emergency detector or a replacement for official review.
