"""TensorBoard logging shared by the experiment entry points."""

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


def open_writer(log_dir):
    if log_dir is None:
        return nullcontext()
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(log_dir))


def log_vqnn_results(log_dir, history, test=None):
    if log_dir is None:
        return
    best = history["best_epoch"]
    metrics = {
        "final/val_accuracy": history["val_accuracy"][best - 1],
        "final/val_loss": history["val_loss"][best - 1],
        "final/total_train_time_s": history["total_train_time_s"],
        "final/best_epoch": best,
    }
    if test is not None:
        metrics.update({"final/test_accuracy": test["accuracy"], "final/test_loss": test["loss"]})
    with open_writer(log_dir) as writer:
        writer.add_hparams({"model": "VQNN", **history["config"]}, metrics, run_name=".")


def log_mlp_results(log_dir, metrics):
    if log_dir is None:
        return
    settings = ("seed", "hidden_layer_sizes", "solver", "max_iter")
    hparams = {key: metrics[key] for key in settings}
    hparams["hidden_layer_sizes"] = str(hparams["hidden_layer_sizes"])
    scores = {f"final/{key}": value for key, value in metrics.items() if key not in settings}
    with open_writer(log_dir / "classical_mlp") as writer:
        writer.add_hparams({"model": "MLP", **hparams}, scores, run_name=".")
