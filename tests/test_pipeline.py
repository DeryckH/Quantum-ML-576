"""Small CPU-only checks for the local simulator pipeline."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "quantum_ml", Path(__file__).resolve().parents[1] / "quantum-ml.py"
)
quantum_ml = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = quantum_ml
spec.loader.exec_module(quantum_ml)


class PipelineTests(unittest.TestCase):
    def test_splits_and_encoding(self):
        data = quantum_ml.prepare_data(42)
        self.assertEqual((len(data.train), len(data.val), len(data.test)), (398, 85, 86))
        for samples in (data.train, data.val, data.test):
            self.assertEqual(samples.shape[1], 4)
            self.assertTrue(np.all(np.abs(samples) <= np.pi + 1e-10))

    def test_parameter_shift_gradient(self):
        data = quantum_ml.prepare_data(42)
        model = quantum_ml.VariationalClassifier(depth=1, entanglement="linear")
        samples, labels = data.train[:3], data.y_train[:3]
        weights = np.array([0.2, -0.1, 0.3, 0.4])
        loss, gradient = model.loss_and_gradient(samples, labels, weights)
        epsilon = 1e-5
        displaced = weights.copy()
        displaced[0] += epsilon
        plus = model.predict_values(samples, displaced)
        displaced[0] -= 2 * epsilon
        minus = model.predict_values(samples, displaced)
        target = 2 * labels - 1
        finite_difference = (np.mean((plus - target) ** 2) - np.mean((minus - target) ** 2)) / (2 * epsilon)
        self.assertGreaterEqual(loss, 0)
        self.assertAlmostEqual(gradient[0], finite_difference, places=5)


if __name__ == "__main__":
    unittest.main()
