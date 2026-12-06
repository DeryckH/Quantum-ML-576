"""Train and score the classical baseline on the VQNN's preprocessed splits."""

from time import perf_counter

from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

from data import load_data


def train_mlp(seed=42, evaluate_test=False):
    data = load_data(random_state=seed)
    model = MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", max_iter=1000,
                          random_state=seed)
    start = perf_counter()
    model.fit(data["X_train"], data["y_train"])
    metrics = {
        "seed": seed,
        "hidden_layer_sizes": model.hidden_layer_sizes,
        "solver": model.solver,
        "max_iter": model.max_iter,
        "iterations": int(model.n_iter_),
        "total_train_time_s": perf_counter() - start,
    }
    splits = ("train", "val", "test") if evaluate_test else ("train", "val")
    for split in splits:
        x, y = data[f"X_{split}"], data[f"y_{split}"]
        metrics[f"{split}_accuracy"] = float(model.score(x, y))
        metrics[f"{split}_loss"] = float(log_loss(y, model.predict_proba(x),
                                                 labels=model.classes_))
    return metrics
