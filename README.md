# Quantum ML (COMP 576)

Four-qubit variational classifier for the Wisconsin Breast Cancer dataset. The shared model lives in `vqnn.py`; `data.py` fits standardization, PCA(4), and angle scaling on the training split only. `quantum-ml.py` is a compatibility entry point for `run_vqnn.py`, not a second model.

## Setup

```bash
conda create -n quantum-ml python=3.11
conda activate quantum-ml
pip install qiskit qiskit-aer qiskit-machine-learning qiskit-ibm-runtime
pip install torch scikit-learn pandas numpy matplotlib tensorboard
```

## Local training

```bash
python run_vqnn.py --depth 2 --entanglement linear --lr 0.01 --epochs 30
# Smaller smoke run (still trains on the full dataset):
python run_vqnn.py --depth 1 --epochs 1
python run_vqnn.py --draw --depth 2
```

The default estimator is **Qiskit Aer in ideal statevector mode**, not an IBM QPU. Pass `--simulator statevector` to compare with Qiskit's reference StatevectorEstimator. `run_vqnn.py` saves `results/<config>.pt` (the best epoch by validation accuracy, breaking ties by validation loss) and `results/<config>_history.json` (training/validation metrics, timings, classical MLP baseline). All runs use the same four scaled PCA features for the VQNN and MLP. Set `--seed` to reproduce splits and initialization; `--no-baseline` skips the MLP. Only after choosing configurations, use `--evaluate-test` to include held-out test metrics. Never rank configurations using the test set.

The proposed sweep is depth 1–3, entanglement `none` or `linear`, learning rate 0.01 or 0.001. `circular` is available as an extra for single runs. Run the 12-configuration grid (potentially hours on CPU) with `python sweep.py --epochs 30`; it ranks by **validation** accuracy (ties broken by loss), saves all weights/history and writes `results/sweep_summary.json` with the top two. To test the workflow cheaply first: `python sweep.py --depths 1 --entanglements none --learning-rates 0.01 --epochs 1`. Only use `--evaluate-test` when ready to evaluate the two selected configurations; it never tests the rest. Plots are not yet implemented. The model uses an angle feature map, trainable RY/RZ gates, individual Z observables, a trainable classical linear readout, BCE loss, and Adam.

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
