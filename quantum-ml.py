"""Train and evaluate a four-qubit variational classifier with Qiskit Aer.

All quantum training is local and noiseless; this script does not use IBM hardware.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class DataSplits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


def prepare_data(seed: int) -> DataSplits:
    data = load_breast_cancer()
    x_train, x_temp, y_train, y_temp = train_test_split(
        data.data, data.target, test_size=0.30, random_state=seed, stratify=data.target
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    # Fit every preprocessing stage on training data only to avoid leakage.
    standardizer = StandardScaler()
    x_train = standardizer.fit_transform(x_train)
    x_val = standardizer.transform(x_val)
    x_test = standardizer.transform(x_test)
    pca = PCA(n_components=4)
    x_train = pca.fit_transform(x_train)
    x_val = pca.transform(x_val)
    x_test = pca.transform(x_test)
    angle_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True)
    return DataSplits(
        angle_scaler.fit_transform(x_train),
        angle_scaler.transform(x_val),
        angle_scaler.transform(x_test),
        y_train, y_val, y_test,
    )


class VariationalClassifier:
    def __init__(self, depth: int, entanglement: str):
        self.depth = depth
        self.entanglement = entanglement
        self.features = ParameterVector("x", 4)
        self.weights = ParameterVector("theta", depth * 4)
        circuit = QuantumCircuit(4)
        for qubit in range(4):
            circuit.ry(self.features[qubit], qubit)
            circuit.rz(self.features[qubit], qubit)
        for layer in range(depth):
            for qubit in range(4):
                circuit.ry(self.weights[4 * layer + qubit], qubit)
            if entanglement == "linear":
                for qubit in range(3):
                    circuit.cx(qubit, qubit + 1)
        # Average Z expectation across all four qubits; predictions lie in [-1, 1].
        observable = SparsePauliOp.from_list(
            [("I" * (3 - qubit) + "Z" + "I" * qubit, 0.25) for qubit in range(4)]
        )
        circuit.save_expectation_value(observable, range(4), label="prediction")
        self.circuit = circuit
        self.simulator = AerSimulator(method="statevector")

    def predict_values(self, samples: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Batch parameter bindings into one Aer job, rather than one job per sample."""
        if len(samples) == 0:
            return np.empty(0)
        binds = {
            parameter: samples[:, i].tolist()
            for i, parameter in enumerate(self.features)
        }
        binds.update({
            parameter: [float(weights[i])] * len(samples)
            for i, parameter in enumerate(self.weights)
        })
        result = self.simulator.run(self.circuit, parameter_binds=[binds]).result()
        if not result.success:
            raise RuntimeError("Aer simulation failed")
        return np.array([result.data(i)["prediction"] for i in range(len(samples))])

    def loss_and_gradient(
        self, samples: np.ndarray, labels: np.ndarray, weights: np.ndarray
    ) -> tuple[float, np.ndarray]:
        # Parameter shift is exact for each trainable RY gate in this circuit.
        # A separate shifted evaluation is needed for each weight.
        base = self.predict_values(samples, weights)
        target = 2 * labels - 1  # 0 (malignant) -> -1; 1 (benign) -> +1
        error = base - target
        gradient = np.empty(len(weights))
        for i in range(len(weights)):
            shifted = weights.copy()
            shifted[i] += np.pi / 2
            plus = self.predict_values(samples, shifted)
            shifted[i] -= np.pi
            minus = self.predict_values(samples, shifted)
            derivative = (plus - minus) / 2
            gradient[i] = np.mean(2 * error * derivative)
        return float(np.mean(error**2)), gradient


def evaluate(model: VariationalClassifier, x: np.ndarray, y: np.ndarray, weights: np.ndarray):
    values = model.predict_values(x, weights)
    predictions = (values >= 0).astype(int)
    return accuracy_score(y, predictions), float(np.mean((values - (2 * y - 1)) ** 2))


def train(model: VariationalClassifier, data: DataSplits, args: argparse.Namespace):
    rng = np.random.default_rng(args.seed)
    weights = rng.normal(0, 0.3, size=len(model.weights))
    first = np.arange(len(data.train))
    if args.max_train is not None:
        first = rng.choice(first, size=min(args.max_train, len(first)), replace=False)
    # Adam optimizer with the requested configurable learning rate.
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    step = 0
    best_accuracy = -1.0
    best_weights = weights.copy()
    for epoch in range(1, args.epochs + 1):
        shuffled = rng.permutation(first)
        losses = []
        for batch in np.array_split(shuffled, range(args.batch_size, len(shuffled), args.batch_size)):
            loss, gradient = model.loss_and_gradient(data.train[batch], data.y_train[batch], weights)
            losses.append(loss)
            step += 1
            m = 0.9 * m + 0.1 * gradient
            v = 0.999 * v + 0.001 * gradient**2
            weights -= args.learning_rate * (m / (1 - 0.9**step)) / (
                np.sqrt(v / (1 - 0.999**step)) + 1e-8
            )
        val_accuracy, val_loss = evaluate(model, data.val, data.y_val, weights)
        print(
            f"epoch {epoch:>3}: train MSE={np.mean(losses):.4f}, "
            f"val MSE={val_loss:.4f}, val accuracy={val_accuracy:.3f}",
            flush=True,
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = weights.copy()
    return best_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--entanglement", choices=("none", "linear"), default="linear")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=None, help="Limit training samples for a quick smoke test")
    parser.add_argument("--save-weights", type=Path, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive")
    if args.max_train is not None and args.max_train < 1:
        parser.error("max-train must be positive")

    data = prepare_data(args.seed)
    model = VariationalClassifier(args.depth, args.entanglement)
    print(f"Training {args.depth}-layer {args.entanglement} VQNN on {len(data.train)} samples", flush=True)
    weights = train(model, data, args)
    val_accuracy, _ = evaluate(model, data.val, data.y_val, weights)
    test_accuracy, test_loss = evaluate(model, data.test, data.y_test, weights)
    print(f"VQNN: validation accuracy={val_accuracy:.3f}, test accuracy={test_accuracy:.3f}, test MSE={test_loss:.4f}")

    # Same four scaled PCA features and split for a classical point of comparison.
    baseline = MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", max_iter=1000, random_state=args.seed)
    baseline.fit(data.train, data.y_train)
    print(
        f"Classical MLP: validation accuracy={baseline.score(data.val, data.y_val):.3f}, "
        f"test accuracy={baseline.score(data.test, data.y_test):.3f}"
    )
    if args.save_weights is not None:
        args.save_weights.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.save_weights, weights=weights, depth=args.depth,
            entanglement=args.entanglement, seed=args.seed,
        )
        print(f"Saved selected weights to {args.save_weights}")


if __name__ == "__main__":
    main()
