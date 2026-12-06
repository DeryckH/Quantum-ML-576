"""Run the proposal's VQNN grid and classical MLP on the same splits.

Default is the full 3 x 2 x 2 grid; training can take a long time on a CPU.
Each configuration logs live curves to TensorBoard under --logdir (default runs/):
    tensorboard --logdir runs

On macOS the run may crash with an OpenMP segfault ("OMP: Error #178");
see the known-issue note in run_vqnn.py.
"""

import argparse
from itertools import product
from pathlib import Path

from qiskit_aer.primitives import EstimatorV2 as AerEstimator

from classical_mlp import train_mlp
from data import load_data
from experiment_logging import experiment_log_dir, log_mlp_results, log_vqnn_test
from vqnn import VQNNConfig, evaluate, save_history, save_model, train_vqnn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--entanglements", nargs="+", choices=("none", "linear"),
                        default=["none", "linear"])
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[0.01, 0.001])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--logdir", default="runs",
                        help="TensorBoard log directory (view live with `tensorboard --logdir runs`); "
                             "pass '' to disable")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="test the top two VQNNs and the MLP after validation selection")
    args = parser.parse_args()
    if (min(args.depths) < 1 or min(args.learning_rates) <= 0 or args.epochs < 1
            or args.batch_size < 1):
        parser.error("depths, learning rates, epochs and batch size must be positive")
    data = load_data(random_state=args.seed)
    estimator = AerEstimator(options={
        "backend_options": {"method": "statevector"},
        "run_options": {"seed_simulator": args.seed},
    })
    args.out.mkdir(parents=True, exist_ok=True)
    log_dir = experiment_log_dir(args.logdir, "sweep")
    entries = []
    for depth, entanglement, lr in product(args.depths, args.entanglements, args.learning_rates):
        config = VQNNConfig(depth=depth, entanglement=entanglement, learning_rate=lr,
                            epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
        model, history = train_vqnn(config, data, estimator=estimator, precision=0,
                                    log_dir=log_dir)
        best = history["best_epoch"] - 1
        entries.append((history["val_accuracy"][best], -history["val_loss"][best],
                        model, history))
        save_history(history, str(args.out / f"{config.name()}_history.json"))
        save_model(model, str(args.out / f"{config.name()}.pt"))

    entries.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    summary = []
    for rank, (accuracy, neg_loss, model, history) in enumerate(entries, 1):
        row = {"rank": rank, "name": history["name"], "best_epoch": history["best_epoch"],
               "val_accuracy": accuracy, "val_loss": -neg_loss,
               "config": history["config"], "num_quantum_params": history["num_quantum_params"],
               "total_train_time_s": history["total_train_time_s"]}
        if rank <= 2 and args.evaluate_test:
            row["test"] = evaluate(model, data["X_test"], data["y_test"])
            log_vqnn_test(history, row["test"])
        summary.append(row)
        print(row, flush=True)
    save_history(summary, str(args.out / "sweep_summary.json"))
    baseline = train_mlp(args.seed, evaluate_test=args.evaluate_test)
    save_history(baseline, str(args.out / "mlp_baseline.json"))
    log_mlp_results(log_dir, baseline)
    print(f"Classical MLP: {baseline}", flush=True)
    print(f"Selected {min(2, len(entries))} configuration(s) on validation data; saved to {args.out}")


if __name__ == "__main__":
    main()
