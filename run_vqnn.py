"""Train ONE VQNN configuration on the ideal simulator and save the results.

Examples:
    python run_vqnn.py                                   # depth 1, linear, lr 0.01
    python run_vqnn.py --depth 3 --entanglement none --lr 0.001 --epochs 50
    python run_vqnn.py --draw                            # just print the circuit

Outputs (in --out, default results/):
    <name>_history.json   per-epoch losses/accuracy/timing + config
    <name>.pt             trained weights (load with vqnn.load_model)
"""

import argparse
import os

from data import load_data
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

    data = load_data()
    model, history = train_vqnn(config, data)
    test = evaluate(model, data["X_test"], data["y_test"])
    history["test_loss"], history["test_accuracy"] = test["loss"], test["accuracy"]
    print(f"\nTest accuracy: {test['accuracy']:.3f}  (loss {test['loss']:.4f})  "
          f"train time {history['total_train_time_s']:.1f}s")

    os.makedirs(args.out, exist_ok=True)
    save_history(history, os.path.join(args.out, f"{config.name()}_history.json"))
    save_model(model, os.path.join(args.out, f"{config.name()}.pt"))
    print(f"Saved to {args.out}/{config.name()}.*")


if __name__ == "__main__":
    main()
