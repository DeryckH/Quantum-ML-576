"""Checks for shared preprocessing, circuit, simulator, and layout validation."""

import unittest

import numpy as np
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from data import load_data
from evaluate_layouts import parse_layout, validate_layout
from vqnn import VQNN, VQNNConfig, build_circuit, evaluate


class PipelineTests(unittest.TestCase):
    def test_splits_and_encoding(self):
        data = load_data()
        self.assertEqual(tuple(len(data[f"X_{split}"]) for split in ("train", "val", "test")),
                         (398, 85, 86))
        for split in ("train", "val", "test"):
            samples = data[f"X_{split}"]
            self.assertEqual(samples.shape[1], 4)
            self.assertTrue(np.all(np.abs(samples) <= np.pi + 1e-10))

    def test_aer_estimator_with_shared_model(self):
        data = load_data()
        qc, x, weights = build_circuit(4, 1, "linear")
        self.assertEqual((qc.num_qubits, len(x), len(weights)), (4, 4, 12))
        estimator = AerEstimator(options={"backend_options": {"method": "statevector"}})
        model = VQNN(VQNNConfig(depth=1), estimator=estimator, precision=0)
        result = evaluate(model, data["X_val"][:2], data["y_val"][:2])
        self.assertTrue(0 <= result["accuracy"] <= 1)
        self.assertTrue(np.isfinite(result["loss"]))

    def test_layout_connectivity(self):
        backend = FakeManilaV2()
        for text in ("0,1,2,3", "1,2,3,4"):
            validate_layout(backend, parse_layout(text))
        with self.assertRaises(ValueError):
            validate_layout(backend, [0, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
