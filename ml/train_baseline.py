"""
Step 3A (Non-Sequential Baseline): TF-IDF (n-grams) + Linear Classifiers.

Trains and evaluates two classical ML baselines on the stratified NYC 311 split:
1. TF-IDF (1-2 n-grams) + LogisticRegression
2. TF-IDF (1-2 n-grams) + LinearSVC

Note: Bag-of-words / TF-IDF ignores long-range word order (non-sequential),
serving as our benchmark to measure the gain from sequential models (BiLSTM & DistilBERT).

Saves:
- ml/artifacts/baseline/tfidf_logreg.joblib
- ml/artifacts/baseline/tfidf_linearsvc.joblib
- ml/artifacts/baseline/metrics.json

Usage:
    python ml/train_baseline.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROCESSED_DIR = Path("ml/data/processed")
OUT_DIR = Path("ml/artifacts/baseline")
LABEL_MAP_PATH = Path("ml/artifacts/label_map.json")


def evaluate_pipeline(
    name: str,
    pipe: Pipeline,
    X_train: list[str],
    y_train: list[int],
    X_val: list[str],
    y_val: list[int],
    X_test: list[str],
    y_test: list[int],
    categories: list[str],
) -> dict:
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    val_pred = pipe.predict(X_val)

    t1 = time.perf_counter()
    test_pred = pipe.predict(X_test)
    infer_ms_per_100 = (time.perf_counter() - t1) / max(len(X_test), 1) * 100.0 * 1000.0

    val_acc = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred, average="macro")
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred, average="macro")

    print(f"\n=== {name} ===")
    print(f"Train time: {train_seconds:.2f}s | Infer: {infer_ms_per_100:.2f} ms / 100 complaints")
    print(f"Val  -> Accuracy: {val_acc:.4f} | Macro-F1: {val_f1:.4f}")
    print(f"Test -> Accuracy: {test_acc:.4f} | Macro-F1: {test_f1:.4f}")
    print(classification_report(y_test, test_pred, target_names=categories, digits=4))

    return {
        "model": name,
        "family": "Non-sequential (TF-IDF n-grams)",
        "train_seconds": round(train_seconds, 3),
        "infer_ms_per_100": round(infer_ms_per_100, 3),
        "val_accuracy": round(float(val_acc), 4),
        "val_macro_f1": round(float(val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    categories: list[str] = meta["categories"]

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train = train_df["text"].fillna("").astype(str).tolist()
    y_train = train_df["label"].astype(int).tolist()
    X_val = val_df["text"].fillna("").astype(str).tolist()
    y_val = val_df["label"].astype(int).tolist()
    X_test = test_df["text"].fillna("").astype(str).tolist()
    y_test = test_df["label"].astype(int).tolist()

    results = []

    logreg_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    results.append(
        evaluate_pipeline(
            "TF-IDF + LogisticRegression",
            logreg_pipe,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            categories,
        )
    )
    joblib.dump(logreg_pipe, OUT_DIR / "tfidf_logreg.joblib")

    svm_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2)),
            ("clf", LinearSVC(random_state=42)),
        ]
    )
    results.append(
        evaluate_pipeline(
            "TF-IDF + LinearSVC",
            svm_pipe,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            categories,
        )
    )
    joblib.dump(svm_pipe, OUT_DIR / "tfidf_linearsvc.joblib")

    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved baseline models and metrics to {OUT_DIR}/")


if __name__ == "__main__":
    main()
