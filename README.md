# Label smoothing and calibration

Train two small neural classifiers from identical weights on the same Fashion-MNIST examples and minibatch order. One uses ordinary cross entropy; the other uses label smoothing. Compare held-out accuracy, prediction confidence and calibration to see what the regularizer actually changes.

This is an independent, transparent NumPy experiment. It supplies its own architecture and hyperparameters rather than reproducing an unavailable original training configuration. It does not assume that smoothing improves accuracy, lowers every prediction's confidence, or improves calibration on every run.

## Run

Requires Python 3.10+ and NumPy. No credentials, GPU or deep-learning framework are needed.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Offline synthetic smoke experiment; no download or fashion images.
python experiment.py

# Real Fashion-MNIST, small held-out experiment.
python experiment.py --dataset fashion --download --train-size 2000 --test-size 500 --epochs 5

# Full official splits; substantially more CPU time and memory.
python experiment.py --dataset fashion --download --train-size 60000 --test-size 10000 --epochs 20
```

On macOS/Linux, activate with `source .venv/bin/activate`. Data is downloaded only when `--dataset fashion --download` is explicit. Subsequent Fashion-MNIST runs can omit `--download` when all four files are cached. Use `--cache path/to/cache` to reuse data outside the project. Files are verified against the compressed-file checksums published by the official dataset repository, and IDX headers, payload lengths and labels are validated before use.

Every run writes measured metrics to `results/paired.json` and a standalone `results/paired.html` report. Change the destination with `--output results/experiment.json`. Generated data/results are ignored by Git. A synthetic or small-subset run checks the pipeline; it is not a full-dataset benchmark.

## Experiment controls

- A one-hidden-layer ReLU network maps pixels to 64 hidden units and ten output logits. SGD has no momentum, dropout, data augmentation, weight decay or stochastic layers.
- Both classifiers use the same initialization seed, training/test subsets, epoch permutations, batches, learning rate and training duration. Only the loss targets differ. Parameter hashes and the shared ordering hash are recorded in the report.
- For ten classes, smoothed targets are `q = (1 - alpha) * one_hot(y) + alpha / 10`. At `alpha=0.1`, the true class has mass `0.91` and each other class `0.01`. This convention spreads smoothing mass over all classes.
- The loss uses stable log-softmax. Its gradient with respect to the logits is `(softmax(logits) - q) / batch_size`. Backpropagation and updates are implemented directly in NumPy.
- Fashion-MNIST subsets are sampled without replacement from the official training and test splits. Pixel values are divided by 255; no test information is used to fit preprocessing or tune hyperparameters. Evaluation always uses the original hard labels.

Use `--smoothing`, `--hidden`, `--rate`, `--epochs`, `--batch-size` and `--seed` to control the run. For a scientific comparison, select hyperparameters on a separate training validation split, evaluate the test set once, and repeat paired comparisons across multiple seeds. This minimal experiment does not automate model selection or statistical significance tests.

## Read the results

| Metric | Meaning |
| --- | --- |
| Accuracy | Fraction whose most probable class is correct; higher is better. |
| Mean confidence | Average maximum predicted probability; its direction alone does not measure quality. |
| NLL | Mean negative log probability of the true class; lower is better. A `1e-15` floor prevents infinite reporting values. |
| Brier score | Mean sum of squared error across all ten class probabilities; lower is better. |
| ECE | Sample-weighted absolute difference between accuracy and confidence in ten equal-width bins; lower is better. |
| Reliability bins | Per-bin sample count, mean confidence and accuracy; empty bins have null statistics. Confidence 1 belongs to the last bin. |

The report also includes smoothed-minus-baseline deltas and training loss histories. The two training losses optimize different targets, so their absolute values are not a like-for-like generalization comparison. ECE depends on binning and sample size; also examine NLL, Brier score and the per-bin counts. A decrease in confidence can improve or worsen calibration depending on how confidence relates to actual correctness.

## Architecture

```mermaid
flowchart LR
    D[Official checked IDX data or synthetic fixture] --> S[Shared train and held-out examples]
    I[Identical seeded parameters] --> B[Baseline cross entropy]
    I --> L[Smoothed cross entropy]
    S --> B
    S --> L
    O[Shared epoch and minibatch order] --> B
    O --> L
    B --> E[Hard-label evaluation]
    L --> E
    E --> R[JSON and HTML comparison]
```

## CODE MAP

| File | Responsibility and connections |
| --- | --- |
| `data.py` | Downloads/verifies official Fashion-MNIST gzip files, validates IDX structure, samples independent train/test splits, or creates a synthetic fixture. Called by the CLI. |
| `model.py` | Builds the seeded ReLU classifier, smoothed targets, stable cross entropy, analytic gradients, SGD and predicted probabilities. Called twice per shared batch. |
| `metrics.py` | Evaluates probability distributions against hard labels and builds reliability bins for accuracy, confidence, NLL, Brier and ECE. |
| `experiment.py` | CLI, paired training controls, initialization/order hashes, histories, evaluation and escaped JSON/HTML reporting. Connects the other three modules. |
| `tests/test_experiment.py` | Finite-difference checks for every model parameter; hand-calculated metric checks; paired reproducibility; learning; invalid IDX/cache rejection; report escaping. |
| `requirements.txt` | The NumPy runtime dependency. |
| `.gitignore` | Excludes caches, environments, generated reports, downloaded datasets and model arrays. |

## Upstream references

- [Official Fashion-MNIST repository and dataset checksums](https://github.com/zalandoresearch/fashion-mnist): 60,000 training images, 10,000 test images, 28 by 28 grayscale pixels and ten classes. The dataset's license applies to downloaded files; they are not bundled here.
- [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629): the uniform-target smoothing formulation and empirical discussion of generalization and calibration.
- [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html): confidence calibration and expected calibration error.
