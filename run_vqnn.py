"""Train ONE VQNN configuration on ideal Aer and save validation-selected weights.

Examples:
    python run_vqnn.py                                   # depth 1, linear, lr 0.01
    python run_vqnn.py --depth 3 --entanglement none --lr 0.001 --epochs 50
    python run_vqnn.py --draw                            # just print the circuit

Outputs (in --out, default results/):
    <name>_history.json   per-epoch losses/accuracy/timing + config
    <name>.pt             validation-selected weights (load with vqnn.load_model)

Use --evaluate-test only after selecting configurations on validation data.
"""

import argparse
import os

from qiskit_aer.primitives import EstimatorV2 as AerEstimator

from classical_mlp import train_mlp
from data import load_data
from experiment_logging import experiment_log_dir, log_mlp_results, log_vqnn_results, open_writer
from vqnn import ENTANGLEMENTS, VQNNConfig, build_circuit, evaluate, save_history, save_model, train_vqnn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--entanglement", choices=ENTANGLEMENTS, default="linear")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    p.add_argument("--logdir", default="runs", help="TensorBoard log root; pass '' to disable")
    p.add_argument("--simulator", choices=("aer", "statevector"), default="aer",
                   help="Aer ideal simulator (default), or Qiskit reference statevector")
    p.add_argument("--no-baseline", action="store_true", help="skip classical MLP comparison")
    p.add_argument("--evaluate-test", action="store_true",
                   help="evaluate held-out test set only after configuration selection")
    p.add_argument("--draw", action="store_true", help="print the circuit and exit")
    args = p.parse_args()

    config = VQNNConfig(depth=args.depth, entanglement=args.entanglement,
                        learning_rate=args.lr, epochs=args.epochs,
                        batch_size=args.batch_size, seed=args.seed)

    if args.draw:
        qc, _, theta = build_circuit(config.n_qubits, config.depth, config.entanglement)
        print(qc.draw(output="text"))
        print(f"{len(theta)} trainable circuit parameters")
        return

    if config.depth < 1 or config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        p.error("depth, epochs, batch-size, and lr must be positive")
    data = load_data(random_state=config.seed)
    estimator = None
    if args.simulator == "aer":
        estimator = AerEstimator(options={
            "backend_options": {"method": "statevector"},
            "run_options": {"seed_simulator": config.seed},
        })
    log_dir = experiment_log_dir(args.logdir, "single")
    run_log = log_dir / config.name() if log_dir is not None else None
    with open_writer(run_log) as writer:
        model, history = train_vqnn(config, data, estimator=estimator, precision=0.0,
                                    writer=writer)
    history["simulator"] = args.simulator
    print(f"\nSelected epoch {history['best_epoch']}; "
          f"train time {history['total_train_time_s']:.1f}s")
    test = None
    if args.evaluate_test:
        test = evaluate(model, data["X_test"], data["y_test"])
        history["test_loss"], history["test_accuracy"] = test["loss"], test["accuracy"]
        print(f"Test accuracy: {test['accuracy']:.3f} (loss {test['loss']:.4f})")
    log_vqnn_results(run_log, history, test)
    if not args.no_baseline:
        history["classical_mlp"] = train_mlp(config.seed, evaluate_test=args.evaluate_test)
        log_mlp_results(log_dir, history["classical_mlp"])
        print(f"Classical MLP: {history['classical_mlp']}")

    os.makedirs(args.out, exist_ok=True)
    save_history(history, os.path.join(args.out, f"{config.name()}_history.json"))
    save_model(model, os.path.join(args.out, f"{config.name()}.pt"))
    print(f"Saved to {args.out}/{config.name()}.*")


if __name__ == "__main__":
    main()
