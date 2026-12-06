"""Variational Quantum Neural Network (VQNN) for the breast cancer task.

This module only *builds and trains one configuration*. The hyperparameter
sweep, noise studies, and IBM hardware runs are meant to be written on top
of it (see README "VQNN" section).

Architecture (n_qubits = 4, one PCA feature per qubit):
    1. Feature map   : RY(x_i) on qubit i (angle encoding; inputs already in [-pi, pi])
    2. Ansatz x depth: RY(theta) + RZ(theta) on every qubit, then entanglement
                       - "none"   : no two-qubit gates
                       - "linear" : CNOT chain 0->1->2->3
                       - "circular": linear + CNOT 3->0
    3. Final RY layer on every qubit
    4. Readout       : <Z_i> for each qubit -> small classical Linear(n, 1) -> logit

Hyperparameters exposed in VQNNConfig: depth, entanglement, learning_rate,
epochs, batch_size, seed. Pass your own `estimator` (noisy Aer, IBM runtime)
and `pass_manager` (transpile to a backend / physical qubit layout) to run
the same model somewhere other than the ideal statevector simulator.
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient
from qiskit_machine_learning.neural_networks import EstimatorQNN
from torch import nn

ENTANGLEMENTS = ("none", "linear", "circular")


@dataclass
class VQNNConfig:
    depth: int = 1                 # number of ansatz layers (proposal: 1-3)
    entanglement: str = "linear"   # "none" | "linear" | "circular"
    learning_rate: float = 0.01    # Adam lr (proposal: 0.01 vs 0.001)
    epochs: int = 30
    batch_size: int = 32
    n_qubits: int = 4
    seed: int = 42

    def name(self) -> str:
        return f"d{self.depth}_{self.entanglement}_lr{self.learning_rate:g}"


# --------------------------------------------------------------------------
# Circuit
# --------------------------------------------------------------------------
def build_circuit(n_qubits: int, depth: int, entanglement: str):
    """Return (circuit, input_params, weight_params)."""
    if entanglement not in ENTANGLEMENTS:
        raise ValueError(f"entanglement must be one of {ENTANGLEMENTS}")
    if depth < 1:
        raise ValueError("depth must be >= 1")

    x = ParameterVector("x", n_qubits)
    # per layer: RY + RZ on every qubit; plus one final RY layer
    theta = ParameterVector("theta", 2 * n_qubits * depth + n_qubits)

    qc = QuantumCircuit(n_qubits)
    for q in range(n_qubits):
        qc.ry(x[q], q)
    qc.barrier()

    k = 0
    for _ in range(depth):
        for q in range(n_qubits):
            qc.ry(theta[k], q); k += 1
            qc.rz(theta[k], q); k += 1
        if entanglement in ("linear", "circular"):
            for q in range(n_qubits - 1):
                qc.cx(q, q + 1)
        if entanglement == "circular" and n_qubits > 2:
            qc.cx(n_qubits - 1, 0)
        qc.barrier()

    for q in range(n_qubits):
        qc.ry(theta[k], q); k += 1

    return qc, list(x), list(theta)


def build_observables(n_qubits: int):
    """One <Z_i> observable per qubit."""
    return [
        SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=n_qubits)
        for i in range(n_qubits)
    ]


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class VQNN(nn.Module):
    """Quantum layer (EstimatorQNN via TorchConnector) + Linear(n, 1) readout."""

    def __init__(self, config: VQNNConfig, estimator=None, pass_manager=None,
                 precision=None, initial_weights=None):
        """
        estimator    : any EstimatorV2. Default = exact StatevectorEstimator.
        pass_manager : transpiles the circuit for a backend; set initial_layout
                       in it to pin the 4 logical qubits to specific physical ones.
        precision    : target std. error per expectation value (shots ~ 1/precision^2).
                       Default 0 (exact) for the statevector estimator, 1/64 otherwise.
        """
        super().__init__()
        self.config = config
        torch.manual_seed(config.seed)
        rng = np.random.default_rng(config.seed)

        qc, x, theta = build_circuit(config.n_qubits, config.depth, config.entanglement)
        self.circuit = qc  # logical (untranspiled) circuit, handy for drawing
        observables = build_observables(config.n_qubits)
        if estimator is None:
            estimator = StatevectorEstimator()
            precision = 0.0 if precision is None else precision
        elif precision is None:
            precision = 0.015625

        if pass_manager is not None:
            # Transpile once here and map observables onto the physical qubits.
            # (EstimatorQNN would not apply the layout to the observables itself.)
            qc = pass_manager.run(qc)
            observables = [op.apply_layout(qc.layout) for op in observables]
        self.isa_circuit = qc

        self.qnn = EstimatorQNN(
            circuit=qc,
            estimator=estimator,
            observables=observables,
            input_params=x,
            weight_params=theta,
            gradient=ParamShiftEstimatorGradient(estimator),
            default_precision=precision,
        )
        if initial_weights is None:
            initial_weights = rng.uniform(-np.pi, np.pi, self.qnn.num_weights)
        self.quantum = TorchConnector(self.qnn, initial_weights=initial_weights)
        self.readout = nn.Linear(config.n_qubits, 1)

    def forward(self, x):
        return self.readout(self.quantum(x)).squeeze(-1)  # logits

    @property
    def num_quantum_params(self) -> int:
        return self.qnn.num_weights


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------
def _to_tensors(X, y):
    return (torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32))


@torch.no_grad()
def evaluate(model: VQNN, X, y) -> dict:
    model.eval()
    Xt, yt = _to_tensors(X, y)
    logits = model(Xt)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, yt).item()
    preds = (logits > 0).float()
    acc = (preds == yt).float().mean().item()
    return {"loss": loss, "accuracy": acc}


def train_vqnn(config: VQNNConfig, data: dict, estimator=None, pass_manager=None,
               precision=None, verbose: bool = True,
               log_dir: str | None = None) -> tuple[VQNN, dict]:
    """Train one configuration. Returns (model, history).

    history has per-epoch train_loss, val_loss, val_accuracy, epoch_time_s,
    plus the config and total training time — everything Derek's sweep needs
    to compare configs on accuracy, convergence, and compute cost.

    log_dir : if set, write live TensorBoard scalars to
              <log_dir>/<config name>_<timestamp>/ (view with
              `tensorboard --logdir <log_dir>`).
    """
    writer = None
    if log_dir:
        from torch.utils.tensorboard import SummaryWriter  # optional dependency
        run_dir = f"{log_dir}/{config.name()}_{time.strftime('%Y%m%d-%H%M%S')}"
        writer = SummaryWriter(run_dir)
        if verbose:
            print(f"TensorBoard logs: {run_dir}")
    model = VQNN(config, estimator=estimator, pass_manager=pass_manager,
                 precision=precision)
    opt = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    Xtr, ytr = _to_tensors(data["X_train"], data["y_train"])
    gen = torch.Generator().manual_seed(config.seed)

    history = {
        "config": asdict(config), "name": config.name(),
        "num_quantum_params": model.num_quantum_params,
        "train_loss": [], "val_loss": [], "val_accuracy": [], "epoch_time_s": [],
    }
    best_score = (-1.0, float("-inf"))
    best_state = deepcopy(model.state_dict())
    t_start = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(Xtr), generator=gen)
        total = 0.0
        for i in range(0, len(Xtr), config.batch_size):
            idx = perm[i:i + config.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        epoch_time = time.perf_counter() - t0

        val = evaluate(model, data["X_val"], data["y_val"])
        history["train_loss"].append(total / len(Xtr))
        history["val_loss"].append(val["loss"])
        history["val_accuracy"].append(val["accuracy"])
        history["epoch_time_s"].append(epoch_time)
        score = (val["accuracy"], -val["loss"])
        if score > best_score:
            best_score = score
            best_state = deepcopy(model.state_dict())
            history["best_epoch"] = epoch + 1
        if writer is not None:
            step = epoch + 1
            writer.add_scalar("loss/train", history["train_loss"][-1], step)
            writer.add_scalar("loss/val", val["loss"], step)
            writer.add_scalar("accuracy/val", val["accuracy"], step)
            writer.add_scalar("time/epoch_s", epoch_time, step)
            writer.flush()  # so TensorBoard shows each epoch as it finishes
        if verbose:
            print(f"[{config.name()}] epoch {epoch + 1:3d}/{config.epochs} "
                  f"train_loss={history['train_loss'][-1]:.4f} "
                  f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.3f} "
                  f"({epoch_time:.1f}s)")

    history["total_train_time_s"] = time.perf_counter() - t_start
    if writer is not None:
        history["tensorboard_log_dir"] = run_dir
        best = history["best_epoch"] - 1
        writer.add_hparams(
            {"model": "VQNN", **history["config"]},
            {"final/val_accuracy": history["val_accuracy"][best],
             "final/val_loss": history["val_loss"][best],
             "final/best_epoch": history["best_epoch"],
             "final/total_train_time_s": history["total_train_time_s"]},
            run_name=".",
        )
        writer.close()
    model.load_state_dict(best_state)  # freeze validation-selected weights before testing
    return model, history


# --------------------------------------------------------------------------
# Save / load trained weights (train on simulator, evaluate on hardware)
# --------------------------------------------------------------------------
def save_model(model: VQNN, path: str):
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict()}, path)


def load_model(path: str, estimator=None, pass_manager=None, precision=None) -> VQNN:
    """Rebuild a trained model, optionally on a different estimator/backend."""
    ckpt = torch.load(path, weights_only=False)
    config = VQNNConfig(**ckpt["config"])
    model = VQNN(config, estimator=estimator, pass_manager=pass_manager, precision=precision)
    model.load_state_dict(ckpt["state_dict"])
    return model


def save_history(history: dict | list[dict], path: str):
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
