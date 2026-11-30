# Sorting the News - News Article Topic Classifier

CompE 510 final project (Team 7). A machine learning demo that classifies news articles into
one of five BBC categories: **tech, business, sport, entertainment, politics**.

The app is built to train and compare three classifiers on the same pipeline — one per team
member. The algorithm implementations are currently **TODO placeholders**; each member adds
their own model as described below.

| Model | To implement in |
| --- | --- |
| SVM | `scripts/train.py` → `build_model("svm")` |
| k-Nearest Neighbors | `scripts/train.py` → `build_model("knn")` |
| Passive-Aggressive | `scripts/train.py` → `build_model("passive_aggressive")` |

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py   # fetches ~2,200 BBC articles into data/ (skipped if present)
python scripts/train.py           # trains implemented models, saves models/ + artifacts/

uvicorn app.main:app --port 8000
```

Then open <http://localhost:8000>, paste an article (or click "Try an example"), and press
**Classify** to see each model's prediction with confidence scores.

## Implementing a model

1. In `scripts/train.py`, implement `build_model()` for your model name: return any
   scikit-learn classifier with `.fit(X, y)` and `.predict(X)`.
2. In `app/main.py`, implement your branch in `probabilities_for()` so the web app can display
   probabilities: return one value per class (in the order of `models/labels.json`) that sums to 1.
   k-NN can return its `predict_proba` row; linear models can return a softmax of their
   `decision_function` row (see `softmax()` in the same file).
3. Re-run `python scripts/train.py` — unimplemented models are skipped, implemented ones are
   trained, evaluated on the held-out test split, saved to `models/`, and charted to `artifacts/`.
4. Restart the app: your model's card comes alive in the UI; unimplemented ones stay greyed out.

## Project layout

- `data/` — dataset (1,225 train / 1,000 test articles, committed so the demo runs offline)
- `scripts/download_data.py` — downloads the dataset from Hugging Face (`SetFit/bbc-news`)
- `scripts/train.py` — shared pipeline + `build_model()` TODOs; writes `models/` and `artifacts/`
- `models/` — vectorizer, `labels.json`, `metrics.json`, plus one joblib file per implemented model
- `artifacts/` — confusion matrices per model + accuracy comparison chart (for the report/slides)
- `app/main.py` — FastAPI backend (`GET /`, `GET /models`, `POST /predict`)
- `app/static/index.html` — single-page frontend, no build step

## How it works

1. The frontend sends the pasted article to `POST /predict`.
2. The app converts it with the saved TF-IDF vectorizer and asks each model for its prediction.
   Models that have not been implemented (or trained yet) are reported as "not implemented".
3. The UI shows one card per model — predicted category, confidence, and the full per-class score
   breakdown — plus each model's held-out test accuracy in the header.
