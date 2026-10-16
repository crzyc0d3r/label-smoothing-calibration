"""Held-out hard-label accuracy, confidence, NLL, Brier score and binned ECE."""
import numpy as np


def evaluate(probability, labels, bins=10):
    probability = np.asarray(probability, dtype=float)
    labels = np.asarray(labels)
    if probability.ndim != 2 or probability.shape[1] < 2 or labels.shape != (len(probability),) or not len(labels):
        raise ValueError("Expected nonempty probability matrix and matching labels")
    if labels.dtype.kind not in "iu" or np.any(labels < 0) or np.any(labels >= probability.shape[1]):
        raise ValueError("Invalid labels")
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("At least one confidence bin is required")
    if not np.all(np.isfinite(probability)) or np.any(probability < 0) or np.any(probability > 1) or not np.allclose(probability.sum(axis=1), 1):
        raise ValueError("Invalid probability distribution")
    confidence = probability.max(axis=1)
    correct = probability.argmax(axis=1) == labels
    assignments = np.minimum((confidence * bins).astype(int), bins - 1)
    reliability = []
    ece = 0.0
    for index in range(bins):
        mask = assignments == index
        count = int(mask.sum())
        accuracy = float(correct[mask].mean()) if count else None
        mean = float(confidence[mask].mean()) if count else None
        if count:
            ece += count / len(labels) * abs(accuracy - mean)
        reliability.append({"lower": index / bins, "upper": (index + 1) / bins,
                            "count": count, "accuracy": accuracy, "confidence": mean})
    one_hot = np.eye(probability.shape[1])[labels]
    return {"accuracy": float(correct.mean()), "mean_confidence": float(confidence.mean()),
            "nll": float(-np.log(np.maximum(probability[np.arange(len(labels)), labels], 1e-15)).mean()),
            "brier": float(np.square(probability - one_hot).sum(axis=1).mean()),
            "ece": float(ece), "reliability": reliability}
