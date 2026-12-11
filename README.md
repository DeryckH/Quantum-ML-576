# Quantum ML (COMP 576)

Four-qubit variational classifier for the Wisconsin Breast Cancer dataset. The shared model lives in `vqnn.py`; `data.py` fits standardization, PCA(4), and angle scaling on the training split only. `quantum-ml.py` is a compatibility entry point for `run_vqnn.py`, not a second model.

## Setup

```bash
conda create -n quantum-ml python=3.11
conda activate quantum-ml
pip install qiskit qiskit-aer qiskit-machine-learning qiskit-ibm-runtime
pip install torch scikit-learn pandas numpy tensorboard
```

## Local training

```bash
python run_vqnn.py --depth 2 --entanglement linear --lr 0.01 --epochs 30
# Smaller smoke run (still trains on the full dataset):
python run_vqnn.py --depth 1 --epochs 1
python run_vqnn.py --draw --depth 2
```

The default estimator is **Qiskit Aer in ideal statevector mode**, not an IBM QPU. Pass `--simulator statevector` to compare with Qiskit's reference StatevectorEstimator. `run_vqnn.py` saves `results/<config>.pt` (the best epoch by validation accuracy, breaking ties by validation loss) and `results/<config>_history.json` (training/validation metrics, timings, classical MLP baseline). All runs use the same four scaled PCA features for the VQNN and MLP. Set `--seed` to reproduce splits and initialization; `--no-baseline` skips the MLP. Only after choosing configurations, use `--evaluate-test` to include held-out test metrics. Never rank configurations using the test set.

## TensorBoard for the full experiment

From the repository directory, run the default grid of 12 VQNN configurations for 30 epochs each and one classical MLP on the same preprocessed splits. The command saves results and TensorBoard logs in separate folders on your Desktop. The thread limits work around the documented OpenMP crash on macOS.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python sweep.py \
  --evaluate-test \
  --out "$HOME/Desktop/Quantum ML Full Experiment/results" \
  --logdir "$HOME/Desktop/Quantum ML Full Experiment/runs"
```

In a second terminal, start TensorBoard and open http://localhost:6006.

```bash
tensorboard --logdir "$HOME/Desktop/Quantum ML Full Experiment/runs"
```

- **Scalars** shows training loss (`loss/train`), validation loss (`loss/val`), validation accuracy (`accuracy/val`), and epoch time (`time/epoch_s`). Each run adds one point per epoch. A one-epoch smoke test shows dots, and a multi-epoch run shows curves.
- **HParams** compares model settings alongside validation loss, accuracy, and total training time. The `classical_mlp` run records its scores after fitting. Shared summary scalars appear under `final/`, with one point per run.
- **Held-out scores** for the two validation-selected VQNNs and the MLP appear under `final/` when you pass `--evaluate-test`. The same scores are stored in `sweep_summary.json` and `mlp_baseline.json`.

Each invocation gets a fresh TensorBoard group. Use a new `--out` folder to preserve prior JSON and checkpoints. Pass `--logdir ''` to disable TensorBoard.

## Sweep

The grid covers depths 1–3, entanglement `none` or `linear`, and learning rates 0.01 or 0.001. `circular` is available for single runs. The sweep ranks VQNNs by validation accuracy, breaking ties by lower validation loss. It saves each VQNN's checkpoint and per-epoch history, the ranked summary, and the MLP's loss, accuracy, and training time. The full sweep can take hours on CPU. For a quick check, use `--depths 1 --entanglements none linear --learning-rates 0.01 --epochs 1 --out results/smoke`. Omit `--evaluate-test` for a validation-only run.

## Fixed-weight layout and noise study

`rank_layouts.py` saves ranked-chain reports under `layout_rankings/`. To find additional candidates, run it with `--additional` and repeat `--exclude Q0,Q1,Q2,Q3` for each already-tested chain. Reversed chain order is treated as the same exclusion. It selects the two best remaining chains, then three consecutive candidates centered around the median rank of the rest.

```bash
python evaluate_layouts.py results/d1_linear_lr0.01.pt --samples 8
# Optional custom connected groups on the local five-qubit fake backend:
python evaluate_layouts.py results/d1_linear_lr0.01.pt --layout 0,1,2,3 --layout 1,2,3,4
```

The local example uses Aer with a calibration-derived noise model from `FakeManilaV2`; it compares identical held-out samples with the **same saved quantum and classical weights** on two connected groups. Aer EstimatorV2 with zero target precision calculates noisy expectation values; its `save_expectation_value` path does **not** simulate readout errors or finite-shot sampling. FakeManila calibration data is illustrative, not current IBM device calibration.

For real hardware only after estimating costs and configuring IBM credentials, explicitly opt in:

```bash
python evaluate_layouts.py results/d1_linear_lr0.01.pt --hardware --backend BACKEND_NAME --layout Q0,Q1,Q2,Q3 --samples 8 --precision 0.1
```

`--hardware` submits jobs to an IBM QPU and consumes your plan quota. Select valid connected qubit chains on the *same* backend; repeat `--layout` to compare groups on identical test samples. Each successful layout evaluation appends the UTC timestamp, model name, backend, selected qubits, and test accuracy to `results/hardware_test_log.csv`. Override the location with `--log-file PATH`. No QPU is contacted by default. Keep training on the simulator, budget shots and circuit executions before running, and treat hardware evaluation as optional if unavailable.

Run tests: `python -m unittest discover -s tests -v`.
