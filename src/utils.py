from __future__ import annotations
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any
from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    average_precision_score,
    f1_score,
)

FIGURES_DIR = Path("figures")
MODELS_DIR = Path("models")
FIGURES_DIR.mkdir(exist_ok=True, parents=True)
MODELS_DIR.mkdir(exist_ok=True, parents=True)

def load_uci_sms(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"])
    df = df.dropna().drop_duplicates()
    df["label"] = df["label"].str.lower().str.strip()
    df["y"] = (df["label"] == "spam").astype(int)
    return df[["text", "y"]].reset_index(drop=True)

def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40, 40)
    return 1.0 / (1.0 + np.exp(-x))

def model_scores(pipe, X):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    elif hasattr(pipe, "decision_function"):
        return pipe.decision_function(X)
    else:
        return pipe.predict(X).astype(float)


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    if np.any(scores < 0) and np.any(scores > 1):
        probs = sigmoid(scores)
    else:
        probs = np.clip(scores, 0, 1)
    y_pred = (probs >= threshold).astype(int)
    ap = average_precision_score(y_true, probs)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["ham", "spam"], digits=4)
    return {"ap": float(ap), "f1": float(f1), "cm": cm.tolist(), "report": report}

def plot_pr_curve(y_true: np.ndarray, scores: np.ndarray, title: str, outpath: Path) -> None:
    if np.any(scores < 0) and np.any(scores > 1):
        probs = sigmoid(scores)
    else:
        probs = np.clip(scores, 0, 1)
    precision, recall, _ = precision_recall_curve(y_true, probs)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()

def plot_confusion(cm: np.ndarray, title: str, outpath: Path) -> None:
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()

def save_model(pipe, path: str | Path, meta: Dict[str, Any]) -> None:
    joblib.dump(pipe, path)
    meta_path = Path(path).with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2))

def load_model(path: str | Path):
    return joblib.load(path)
