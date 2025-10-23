from __future__ import annotations
from typing import List, Tuple
import numpy as np
from .utils import load_model, model_scores, sigmoid

def predict_texts(texts: List[str], model_path: str, threshold: float = 0.5) -> List[Tuple[str, float]]:
    pipe = load_model(model_path)
    scores = model_scores(pipe, texts)

    if np.any(scores < 0) and np.any(scores > 1):
        probs = sigmoid(scores)
    else:
        probs = np.clip(scores, 0, 1)

    labels = np.where(probs >= threshold, "spam", "ham")
    return list(zip(labels.tolist(), probs.astype(float).tolist()))
