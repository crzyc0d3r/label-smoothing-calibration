import gzip
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from data import fashion, parse_idx, synthetic
from experiment import render_report, run_pair
from metrics import evaluate
from model import Classifier, cross_entropy, targets


class MathTests(unittest.TestCase):
    def test_targets_preserve_mass_and_zero_matches_hard_labels(self):
        np.testing.assert_allclose(targets(np.array([1]), 4, 0.2), [[0.05, 0.85, 0.05, 0.05]])
        np.testing.assert_array_equal(targets(np.array([1]), 4, 0), [[0, 1, 0, 0]])
        with self.assertRaises(ValueError):
            targets(np.array([4]), 4, 0.1)

    def test_cross_entropy_is_stable_for_extreme_logits(self):
        loss, gradient, probability = cross_entropy(np.array([[1000., -1000.]]), np.array([0]), 0.2)
        self.assertAlmostEqual(loss, 200.0)
        np.testing.assert_allclose(gradient, [[0.1, -0.1]])
        np.testing.assert_allclose(probability, [[1, 0]])

    def test_all_parameter_gradients_match_finite_differences(self):
        model = Classifier(3, 4, 10, 8)
        x = np.random.default_rng(4).normal(size=(3, 3))
        y = np.array([1, 2, 4])
        _, analytic = model.gradients(x, y, 0.15)
        epsilon = 1e-5
        for name, parameter in model.params.items():
            numerical = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + epsilon
                plus = model.gradients(x, y, 0.15)[0]
                parameter[index] = original - epsilon
                minus = model.gradients(x, y, 0.15)[0]
                parameter[index] = original
                numerical[index] = (plus - minus) / (2 * epsilon)
            np.testing.assert_allclose(analytic[name], numerical, atol=1e-7, rtol=1e-5)

    def test_metrics_match_hand_calculation_and_include_confidence_one(self):
        result = evaluate(np.array([[0.8, 0.2], [0.4, 0.6]]), np.array([0, 0]), bins=2)
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["mean_confidence"], 0.7)
        self.assertAlmostEqual(result["nll"], -math.log(0.8 * 0.4) / 2)
        self.assertAlmostEqual(result["brier"], 0.4)
        self.assertAlmostEqual(result["ece"], 0.2)
        perfect = evaluate(np.eye(2), np.array([0, 1]))
        self.assertEqual(perfect["ece"], 0)
        self.assertEqual(perfect["reliability"][-1]["count"], 2)

    def test_metrics_reject_invalid_distributions(self):
        for bad in ([[0.4, 0.4]], [[1.1, -0.1]], [[float("nan"), 0.5]]):
            with self.assertRaises(ValueError):
                evaluate(np.array(bad), np.array([0]))


class ExperimentTests(unittest.TestCase):
    def test_paired_zero_smoothing_and_reproducibility(self):
        data = synthetic(80, 30, 3)
        a = run_pair(*data, smoothing=0, epochs=3, hidden=12, seed=9)
        b = run_pair(*data, smoothing=0, epochs=3, hidden=12, seed=9)
        self.assertEqual(a, b)
        self.assertTrue(a["controls"]["identical_initialization"])
        self.assertEqual(a["metrics"]["baseline"], a["metrics"]["smoothed"])
        self.assertTrue(all(value == 0 for value in a["delta_smoothed_minus_baseline"].values()))

    def test_training_learns_and_smoothing_changes_predictions(self):
        result = run_pair(*synthetic(200, 80, 2), epochs=10, batch_size=40, hidden=24, rate=0.1)
        self.assertLess(result["history"][-1]["baseline_training_loss"], result["history"][0]["baseline_training_loss"])
        self.assertGreater(result["metrics"]["baseline"]["accuracy"], 0.7)
        self.assertNotEqual(result["metrics"]["baseline"]["mean_confidence"], result["metrics"]["smoothed"]["mean_confidence"])

    def test_official_idx_shapes_and_corrupt_payload(self):
        images = struct.pack(">IIII", 2051, 2, 28, 28) + bytes(2 * 784)
        labels = struct.pack(">II", 2049, 2) + bytes([0, 9])
        x, y = parse_idx(images, labels)
        self.assertEqual(x.shape, (2, 784))
        np.testing.assert_array_equal(y, [0, 9])
        for invalid in (images[:-1], struct.pack(">IIII", 2051, 2, 14, 56) + bytes(2 * 784)):
            with self.assertRaises(ValueError):
                parse_idx(invalid, labels)

    def test_missing_data_requires_explicit_download_and_bad_cache_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                fashion(Path(directory), 10, 10, 1, False)
            (Path(directory) / "train-images-idx3-ubyte.gz").write_bytes(gzip.compress(b"corrupt"))
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                fashion(Path(directory), 10, 10, 1, False)

    def test_report_escapes_dataset_text(self):
        result = run_pair(*synthetic(20, 10, 2), epochs=1, hidden=8)
        result["dataset"] = "<script>bad()</script>"
        rendered = render_report(result)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)


if __name__ == "__main__":
    unittest.main()
