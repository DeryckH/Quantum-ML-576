"""Evaluate a frozen VQNN on connected four-qubit layouts (no retraining).

Defaults to a local, calibration-derived Aer noise model from FakeManilaV2.
Real IBM hardware is only used when --hardware --backend NAME is explicitly set.
"""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from data import load_data
from vqnn import evaluate, load_model


def log_hardware_result(path, model_name, backend_name, layout, accuracy, sample_count, precision):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("logged_at_utc", "model_name", "backend", "qubits",
                        "sample_count", "precision", "test_accuracy"),
        )
        if write_header:
            writer.writeheader()
        writer.writerow({
            "logged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_name": model_name,
            "backend": backend_name,
            "qubits": ",".join(map(str, layout)),
            "sample_count": sample_count,
            "precision": precision,
            "test_accuracy": accuracy,
        })


def parse_layout(text):
    try:
        layout = [int(part) for part in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("layout must contain four comma-separated qubit IDs") from exc
    if len(layout) != 4 or len(set(layout)) != 4 or any(qubit < 0 for qubit in layout):
        raise argparse.ArgumentTypeError("layout must contain four distinct, nonnegative qubit IDs")
    return layout


def validate_layout(backend, layout):
    if any(qubit >= backend.num_qubits for qubit in layout):
        raise ValueError(f"layout {layout} exceeds backend's {backend.num_qubits} qubits")
    edges = {frozenset(edge) for edge in backend.coupling_map.get_edges()}
    if any(frozenset((left, right)) not in edges for left, right in zip(layout, layout[1:])):
        raise ValueError(f"layout {layout} is not a connected linear chain on {backend.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="saved results/<config>.pt from run_vqnn.py")
    parser.add_argument("--layout", type=parse_layout, action="append",
                        help="four qubits in chain order; repeat for multiple groups")
    parser.add_argument("--samples", type=int, default=8, help="same first N test samples for every layout")
    parser.add_argument("--hardware", action="store_true", help="submit jobs to an IBM QPU (not free simulation)")
    parser.add_argument("--backend", help="IBM backend name (required with --hardware)")
    parser.add_argument("--precision", type=float, default=0.1,
                        help="target estimator precision on hardware (default: 0.1)")
    parser.add_argument("--log-file", type=Path, default=Path("results/hardware_test_log.csv"),
                        help="append IBM hardware results to this CSV file")
    args = parser.parse_args()
    if args.samples < 1 or args.precision <= 0:
        parser.error("samples and precision must be positive")
    if args.hardware and not args.backend:
        parser.error("--hardware requires --backend")
    if args.backend and not args.hardware:
        parser.error("--backend requires --hardware")

    if args.hardware:
        from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService
        backend = QiskitRuntimeService().backend(args.backend)
        layouts = args.layout or []
        if not layouts:
            parser.error("specify at least one --layout when using hardware")
    else:
        backend = FakeManilaV2()  # five-qubit fake backend: two connected four-qubit chains
        layouts = args.layout or [[0, 1, 2, 3], [1, 2, 3, 4]]

    for layout in layouts:
        validate_layout(backend, layout)
    # Load once without a backend to recover the original split seed and ideal result.
    ideal = load_model(args.checkpoint)
    model_name = ideal.config.name()
    data = load_data(random_state=ideal.config.seed)
    count = min(args.samples, len(data["X_test"]))
    x, y = data["X_test"][:count], data["y_test"][:count]
    print(f"Same {count} held-out samples across all layouts; ideal: {evaluate(ideal, x, y)}", flush=True)

    for layout in layouts:
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                          initial_layout=layout)
        if args.hardware:
            estimator = EstimatorV2(mode=backend)
            precision = args.precision
        else:
            simulator = AerSimulator.from_backend(backend, method="density_matrix")
            estimator = AerEstimator.from_backend(simulator)
            # Aer EstimatorV2 adds Gaussian noise when precision > 0; use 0 here
            # to isolate the calibration-derived gate/readout noise model.
            precision = 0.0
        model = load_model(args.checkpoint, estimator=estimator,
                           pass_manager=pm, precision=precision)
        result = evaluate(model, x, y)
        print(f"{backend.name} layout={layout}: {result}", flush=True)
        if args.hardware:
            log_hardware_result(args.log_file, model_name, backend.name,
                                layout, result["accuracy"], count, args.precision)


if __name__ == "__main__":
    main()
