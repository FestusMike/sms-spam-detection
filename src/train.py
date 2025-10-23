from __future__ import annotations
from pathlib import Path
from typing import Dict
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV


from .utils import (
    load_uci_sms,
    model_scores,
    evaluate_scores,
    plot_pr_curve,
    plot_confusion,
    save_model,
    FIGURES_DIR,
)

def _vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
    )

def _candidates() -> Dict[str, Pipeline]:
    vec = _vectorizer()
    return {
        "lr": Pipeline([("tfidf", vec), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "svm": Pipeline([("tfidf", vec),
                 ("clf", CalibratedClassifierCV(LinearSVC(), cv=5, method="sigmoid"))]),

        "mnb": Pipeline([("tfidf", vec), ("clf", MultinomialNB())]),
    }

def train_and_evaluate(data_path: str, save_path: str) -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df = load_uci_sms(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=42
    )

    best = None
    results = []

    for name, pipe in _candidates().items():
        pipe.fit(X_train, y_train)
        scores = model_scores(pipe, X_test)
        metrics = evaluate_scores(y_test.values, scores, threshold=0.5)
        results.append((name, metrics, scores, pipe))
        print(f"{name.upper()}  AP(PR-AUC)={metrics['ap']:.4f}  F1@0.5={metrics['f1']:.4f}")
        print(metrics["report"])

    results.sort(key=lambda r: r[1]["ap"], reverse=True)
    best_name, best_metrics, best_scores, best_pipe = results[0]
    print(f"\nBest model: {best_name.upper()}  (PR-AUC={best_metrics['ap']:.4f})")

    plot_pr_curve(
        y_test.values,
        best_scores,
        title=f"PR Curve ({best_name.upper()})",
        outpath=FIGURES_DIR / "pr_curve.png",
    )

    cm = np.array(best_metrics["cm"])
    plot_confusion(cm, title=f"Confusion Matrix ({best_name.upper()} @0.5)", outpath=FIGURES_DIR / "confusion_matrix.png")

    meta = {
        "model": best_name,
        "metrics": {"ap": best_metrics["ap"], "f1": best_metrics["f1"]},
        "threshold": 0.5,
    }
    save_model(best_pipe, save_path, meta)
    print(f"Saved best pipeline to {save_path}")
