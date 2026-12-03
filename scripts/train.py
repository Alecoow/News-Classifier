"""Train the news classifiers and save artifacts for the web app.

Run after scripts/download_data.py. Produces:
  models/   vectorizer + one joblib file per implemented model, plus labels.json and metrics.json
  artifacts/ confusion matrix PNG per model and an accuracy comparison chart

The three algorithms are placeholders: each team member implements one in
build_model() below (and the matching branch in app/main.py:probabilities_for).
Unimplemented models are skipped here and shown as "not implemented" in the web app.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"


def class_names() -> list:
    """Read the canonical class names (in label-index order) from the dataset itself."""
    with open(DATA_DIR / "train.jsonl") as handle:
        mapping = {}
        for line in handle:
            row = json.loads(line)
            mapping[row["label"]] = row["label_text"]
    return [mapping[i] for i in range(len(mapping))]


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


def build_model(name: str):
    """Create the estimator for the given model name.

    TODO: each team member implements one of the three:
      - "svm": Support Vector Machine
      - "knn": k-Nearest Neighbors
      - "passive_aggressive": Passive-Aggressive

    Return any scikit-learn classifier with .fit(X, y) and .predict(X).
    The web app also needs per-class probabilities from your model:
    implement the matching branch in probabilities_for() in app/main.py.
    """
    if name == "knn":
        return KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="cosine",
            algorithm="brute"
        )
    if name == "passive_aggressive":
        return PassiveAggressiveClassifier(
            C=1.0,
            max_iter=1000,
            random_state=42,
            tol=1e-3
        )
    if name == "naive_bayes":
        return MultinomialNB(alpha=1.0)
        
    raise NotImplementedError(
        f"Model '{name}' is not implemented yet. "
        "Implement it in build_model() in scripts/train.py."
    )


def load_split(name: str):
    path = DATA_DIR / f"{name}.jsonl"
    with open(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    texts = [row["text"] for row in rows]
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    return texts, labels


def plot_confusion_matrix(confusion, model_name: str, names: list) -> None:
    confusion = np.asarray(confusion)
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    image = axis.imshow(confusion, interpolation="nearest", cmap="Blues")
    axis.set_title(f"Confusion matrix - {MODEL_TITLES[model_name]}")
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    ticks = range(len(names))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels(names, rotation=30, ha="right")
    axis.set_yticklabels(names)
    for i in ticks:
        for j in ticks:
            color = "white" if confusion[i, j] > confusion.max() / 2 else "black"
            axis.text(j, i, confusion[i, j], ha="center", va="center", color=color)
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(ARTIFACTS_DIR / f"confusion_{model_name}.png", dpi=110)
    plt.close(figure)


def plot_accuracy_comparison(metrics: dict) -> None:
    names = list(metrics)
    accuracies = [metrics[name]["accuracy"] for name in names]
    colors = ["#2563eb", "#16a34a", "#dc2626"]
    figure, axis = plt.subplots(figsize=(6.5, 3.4))
    axis.bar(names, accuracies, color=colors[: len(names)])
    axis.set_ylim(0.5, 1.0)
    axis.set_ylabel("Test accuracy")
    axis.set_title("Test accuracy by model (1,000 held-out BBC articles)")
    for index, name in enumerate(names):
        axis.text(index, accuracies[index] + 0.01, f"{accuracies[index]:.1%}", ha="center")
    figure.tight_layout()
    figure.savefig(ARTIFACTS_DIR / "accuracy_comparison.png", dpi=110)
    plt.close(figure)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_texts, train_labels = load_split("train")
    test_texts, test_labels = load_split("test")
    print(f"Loaded {len(train_texts)} train / {len(test_texts)} test articles")
    names = class_names()
    print(f"Categories: {names}")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.joblib")
    (MODELS_DIR / "labels.json").write_text(json.dumps(names, indent=2))

    metrics = {}
    for name, title in MODEL_TITLES.items():
        try:
            model = build_model(name)
        except NotImplementedError as error:
            print(f"{title:>24}: SKIPPED ({error})")
            continue
        model.fit(x_train, train_labels)
        predictions = model.predict(x_test)
        accuracy = float(accuracy_score(test_labels, predictions))
        report = classification_report(test_labels, predictions, target_names=names, output_dict=True)
        metrics[name] = {
            "title": title,
            "accuracy": round(accuracy, 4),
            "test_samples": int(len(test_labels)),
            "per_class": {cls: {key: round(float(value), 4) for key, value in report[cls].items()} for cls in names},
            "confusion_matrix": confusion_matrix(test_labels, predictions).tolist(),
        }
        joblib.dump(model, MODELS_DIR / MODEL_FILES[name])
        plot_confusion_matrix(metrics[name]["confusion_matrix"], name, names)
        print(f"{title:>24}: test accuracy {accuracy:.1%}")

    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if metrics:
        plot_accuracy_comparison(metrics)
        print(f"Saved {len(metrics)} model artifact(s) to {MODELS_DIR} and charts to {ARTIFACTS_DIR}")
    else:
        print("No models implemented yet. Saved the vectorizer and labels; implement build_model() and re-run.")


if __name__ == "__main__":
    main()
