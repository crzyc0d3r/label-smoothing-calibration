"""A small ReLU classifier and stable, differentiable smoothed cross entropy."""
from __future__ import annotations

import hashlib
import numpy as np


def targets(labels: np.ndarray, classes: int, smoothing: float) -> np.ndarray:
    if not 0 <= smoothing < 1 or classes < 2:
        raise ValueError("Require 0 <= smoothing < 1 and at least two classes")
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu":
        raise ValueError("Labels must be a nonempty integer vector")
    if np.any(labels < 0) or np.any(labels >= classes):
        raise ValueError("Class label out of range")
    result = np.full((len(labels), classes), smoothing / classes)
    result[np.arange(len(labels)), labels] += 1 - smoothing
    return result


def cross_entropy(logits: np.ndarray, labels: np.ndarray, smoothing: float):
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2 or not np.all(np.isfinite(logits)):
        raise ValueError("Logits must be a finite matrix")
    expected = targets(labels, logits.shape[1], smoothing)
    if expected.shape != logits.shape:
        raise ValueError("Logits and labels have different lengths")
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_prob = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probability = np.exp(log_prob)
    loss = -float(np.sum(expected * log_prob) / len(labels))
    return loss, (probability - expected) / len(labels), probability


class Classifier:
    def __init__(self, inputs: int, hidden: int, classes: int, seed: int):
        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)),
            "b1": np.zeros(hidden),
            "w2": rng.normal(0, np.sqrt(2 / hidden), (hidden, classes)),
            "b2": np.zeros(classes),
        }

    def digest(self) -> str:
        return hashlib.sha256(b"".join(p.tobytes() for p in self.params.values())).hexdigest()

    def gradients(self, x, labels, smoothing):
        p = self.params
        pre = x @ p["w1"] + p["b1"]
        hidden = np.maximum(pre, 0)
        loss, delta, _ = cross_entropy(hidden @ p["w2"] + p["b2"], labels, smoothing)
        back = (delta @ p["w2"].T) * (pre > 0)
        return loss, {"w1": x.T @ back, "b1": back.sum(axis=0),
                      "w2": hidden.T @ delta, "b2": delta.sum(axis=0)}

    def step(self, x, labels, smoothing, rate):
        loss, gradients = self.gradients(x, labels, smoothing)
        for key in self.params:
            self.params[key] -= rate * gradients[key]
        return loss

    def predict(self, x):
        p = self.params
        logits = np.maximum(x @ p["w1"] + p["b1"], 0) @ p["w2"] + p["b2"]
        logits -= logits.max(axis=1, keepdims=True)
        values = np.exp(logits)
        return values / values.sum(axis=1, keepdims=True)
