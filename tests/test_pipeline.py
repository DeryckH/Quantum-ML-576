"""Checks for shared preprocessing, circuit, simulator, and layout validation."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from data import load_data
from evaluate_layouts import log_hardware_result, parse_layout, validate_layout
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

    def test_hardware_results_append_to_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "hardware_results.csv"
            log_hardware_result(path, "d1_linear_lr0.01", "ibm_kingston",
                                [1, 3, 5, 7], 0.75, 8, 0.1)
            log_hardware_result(path, "d1_linear_lr0.01", "ibm_kingston",
                                [2, 4, 6, 8], 0.875, 8, 0.1)

            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["model_name"], "d1_linear_lr0.01")
            self.assertEqual(rows[0]["backend"], "ibm_kingston")
            self.assertEqual(rows[0]["qubits"], "1,3,5,7")
            self.assertEqual(rows[0]["sample_count"], "8")
            self.assertEqual(rows[0]["precision"], "0.1")
            self.assertEqual(float(rows[0]["test_accuracy"]), 0.75)
            self.assertTrue(rows[0]["logged_at_utc"].endswith("+00:00"))
            self.assertEqual(rows[1]["qubits"], "2,4,6,8")


if __name__ == "__main__":
    unittest.main()
