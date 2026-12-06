"""TensorBoard helpers for grouping runs and recording final metrics."""

from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def experiment_log_dir(root, name):
    if not root:
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(root) / f"{name}_{stamp}_{uuid4().hex[:8]}"
    print(f"TensorBoard logs: {path}", flush=True)
    return path


def open_writer(path):
    if path is None:
        return nullcontext()
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(path))


def log_vqnn_test(history, test):
    path = history.get("tensorboard_log_dir")
    if path:
        with open_writer(path) as writer:
            writer.add_scalar("final/test_accuracy", test["accuracy"], 0)
            writer.add_scalar("final/test_loss", test["loss"], 0)


def log_mlp_results(log_dir, metrics):
    if log_dir is None:
        return
    settings = ("seed", "hidden_layer_sizes", "solver", "max_iter")
    hparams = {key: metrics[key] for key in settings}
    hparams["hidden_layer_sizes"] = str(hparams["hidden_layer_sizes"])
    scores = {f"final/{key}": value for key, value in metrics.items() if key not in settings}
    with open_writer(log_dir / "classical_mlp") as writer:
        writer.add_hparams({"model": "MLP", **hparams}, scores, run_name=".")
