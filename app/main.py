"""FastAPI app: paste a news article, get predictions from all three models.

Run with: uvicorn app.main:app --port 8000  (from the repo root)

Models are trained by scripts/train.py. Models that have not been
implemented (see build_model() in scripts/train.py) appear in the UI
as "not implemented yet".
"""

import json
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore", category=FutureWarning, message=".*PassiveAggressiveClassifier.*")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MODEL_FILES = {
    "naive_bayes": "naive_bayes.joblib",
    "knn": "knn.joblib",
    "passive_aggressive": "passive_aggressive.joblib",
}

MODEL_TITLES = {
    "naive_bayes": "Multinomial Naive Bayes",
    "knn": "k-Nearest Neighbors",
    "passive_aggressive": "Passive-Aggressive",
}

SOFTMAX_TEMPERATURE = 3.0
MAX_TEXT_LENGTH = 10_000


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = (scores - scores.max()) * SOFTMAX_TEMPERATURE
    weights = np.exp(shifted)
    return weights / weights.sum()


def load_json(name: str):
    path = MODELS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    vectorizer_path = MODELS_DIR / "vectorizer.joblib"
    app.state.vectorizer = joblib.load(vectorizer_path) if vectorizer_path.exists() else None
    labels = load_json("labels.json")
    app.state.labels = labels if labels is not None else []
    metrics = load_json("metrics.json")
    app.state.metrics = metrics if metrics is not None else {}
    app.state.models = {}
    for name, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if path.exists():
            app.state.models[name] = joblib.load(path)
    if not app.state.models:
        print("Warning: no trained models found. Run scripts/train.py after implementing build_model().")
    yield


app = FastAPI(title="Sorting the News", lifespan=lifespan)


class ArticleIn(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)


def not_implemented(title: str) -> dict:
    return {
        "title": title,
        "status": "not_implemented",
        "prediction": None,
        "confidence": None,
        "scores": None,
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/models")
def model_info():
    info = {}
    for name, title in MODEL_TITLES.items():
        metrics = app.state.metrics.get(name)
        info[name] = {
            "title": title,
            "accuracy": metrics["accuracy"] if metrics else None,
            "test_samples": metrics["test_samples"] if metrics else None,
        }
    return info


def probabilities_for(name: str, model, vector) -> np.ndarray:
    """Turn one model's raw output into per-class probabilities.

    TODO: each team member implements the branch for their own model.
    The returned array must have one entry per class, in the order of
    models/labels.json, with non-negative values that sum to 1.
    For example, a k-NN classifier can return its predict_proba row,
    and a linear model can return a softmax of its decision_function row.
    """
    if name in ("knn", "naive_bayes"):
        scores = model.predict_proba(vector)[0]
        classes = model.classes_

    elif name == "passive_aggressive":
        raw_scores = model.decision_function(vector)
        classes = model.classes_
        scores = softmax(raw_scores[0])

    else:
        raise NotImplementedError(
            f"Probabilities for '{name}' are not implemented yet."
        )

    probabilities = np.zeros(int(max(classes)) + 1)

    for i, class_index in enumerate(classes):
        probabilities[int(class_index)] = scores[i]
    return probabilities


@app.post("/predict")
def predict(article: ArticleIn):
    text = article.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="The article is empty.")
    if app.state.vectorizer is None:
        raise HTTPException(
            status_code=503,
            detail="The app is not trained yet. Implement a model in scripts/train.py, run it, then restart the app.",
        )

    vector = app.state.vectorizer.transform([text])[0]
    if vector.nnz == 0:
        raise HTTPException(status_code=422, detail="No recognizable English words found in the input.")

    results = {}
    for name, title in MODEL_TITLES.items():
        model = app.state.models.get(name)
        if model is None:
            results[name] = not_implemented(title)
            continue
        try:
            probabilities = probabilities_for(name, model, vector)
        except NotImplementedError:
            results[name] = not_implemented(title)
            continue
        probabilities = np.asarray(probabilities)
        predicted = int(np.argmax(probabilities))
        results[name] = {
            "title": title,
            "status": "ok",
            "prediction": app.state.labels[predicted],
            "confidence": round(float(probabilities.max()), 4),
            "scores": {app.state.labels[i]: round(float(score), 4) for i, score in enumerate(probabilities)},
        }
    return {"models": results, "metrics": app.state.metrics}
