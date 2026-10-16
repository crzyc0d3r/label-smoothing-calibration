"""Run paired SGD experiments with matching initialization and batch order."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from data import fashion, synthetic
from metrics import evaluate
from model import Classifier


def run_pair(x_train, y_train, x_test, y_test, *, smoothing=0.1, epochs=5,
             batch_size=128, hidden=64, rate=0.05, seed=7):
    if epochs < 1 or batch_size < 1 or hidden < 1 or not np.isfinite(rate) or rate <= 0 or not 0 <= smoothing < 1:
        raise ValueError("Invalid training settings")
    if len(x_train) != len(y_train) or not len(y_train) or x_train.ndim != 2 or x_test.ndim != 2 or x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Invalid feature shapes")
    if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(x_test)):
        raise ValueError("Features must be finite")
    models = [Classifier(x_train.shape[1], hidden, 10, seed) for _ in range(2)]
    initial = [model.digest() for model in models]
    rng = np.random.default_rng(seed + 1)
    order_hash = hashlib.sha256()
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(y_train))
        order_hash.update(order.astype("<i8").tobytes())
        totals = [0.0, 0.0]
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            for index, alpha in enumerate((0.0, smoothing)):
                totals[index] += models[index].step(x_train[batch], y_train[batch], alpha, rate) * len(batch)
        history.append({"epoch": epoch + 1, "baseline_training_loss": totals[0] / len(order),
                        "smoothed_training_loss": totals[1] / len(order)})
    results = {}
    for name, model in zip(("baseline", "smoothed"), models):
        # Evaluation uses hard truth labels for both models, never smoothed targets.
        results[name] = evaluate(model.predict(x_test), y_test)
    return {"controls": {"initialization_hashes": initial, "identical_initialization": initial[0] == initial[1],
                         "shared_minibatch_order_sha256": order_hash.hexdigest(), "seed": seed},
            "settings": {"smoothing": smoothing, "epochs": epochs, "batch_size": batch_size,
                         "hidden": hidden, "learning_rate": rate, "train_size": len(y_train), "test_size": len(y_test)},
            "history": history, "metrics": results,
            "delta_smoothed_minus_baseline": {key: results["smoothed"][key] - results["baseline"][key]
                                               for key in ("accuracy", "mean_confidence", "nll", "brier", "ece")}}


def render_report(report):
    keys = ("accuracy", "mean_confidence", "nll", "brier", "ece")
    rows = "".join(f"<tr><th>{key}</th><td>{report['metrics']['baseline'][key]:.4f}</td>"
                   f"<td>{report['metrics']['smoothed'][key]:.4f}</td></tr>" for key in keys)
    return ("<!doctype html><meta charset='utf-8'><title>Label smoothing comparison</title>"
            "<style>body{font:16px system-ui;max-width:900px;margin:40px auto}table{border-collapse:collapse}"
            "th,td{padding:10px;border:1px solid #ddd}pre{white-space:pre-wrap}</style>"
            f"<h1>Label smoothing comparison</h1><p>Dataset: {html.escape(report['dataset'])}</p>"
            "<p>Same initial weights and minibatch order. Confidence is distinct from calibration. "
            "A small subset or synthetic run is a smoke test, not a benchmark.</p>"
            "<table><tr><th>Metric</th><th>Baseline</th><th>Smoothed</th></tr>" + rows + "</table>"
            "<p>Higher accuracy is better; lower NLL, Brier score and ECE are better. "
            "Confidence alone has no preferred direction.</p><h2>Complete measured results</h2><pre>" +
            html.escape(json.dumps(report, indent=2)) + "</pre>")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "fashion"), default="synthetic")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path("data/fashion"))
    for name, default in (("train-size", 1000), ("test-size", 300), ("epochs", 5),
                          ("batch-size", 128), ("hidden", 64), ("seed", 7)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("results/paired.json"))
    args = parser.parse_args(argv)
    if args.train_size < 1 or args.test_size < 1:
        parser.error("Subset sizes must be positive")
    try:
        splits = (fashion(args.cache, args.train_size, args.test_size, args.seed, args.download)
                  if args.dataset == "fashion" else synthetic(args.train_size, args.test_size, args.seed))
        report = run_pair(*splits, smoothing=args.smoothing, epochs=args.epochs, batch_size=args.batch_size,
                          hidden=args.hidden, rate=args.rate, seed=args.seed)
    except (ValueError, OSError) as error:
        parser.exit(1, str(error) + "\n")
    report["dataset"] = "Fashion-MNIST official held-out split" if args.dataset == "fashion" else "Synthetic class prototypes (offline smoke only)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".html").write_text(render_report(report), encoding="utf-8")
    print(json.dumps({"dataset": report["dataset"], "metrics": {name: {k: v for k, v in metrics.items() if k != "reliability"}
                      for name, metrics in report["metrics"].items()}}, indent=2))
    print(f"Reports: {args.output} and {args.output.with_suffix('.html')}")


if __name__ == "__main__":
    main()
