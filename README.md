NGL, never made a readme so here's all the install stuff so yall can get started.

Run all of this in the terminal: 
conda create -n quantum-ml python=3.11
conda activate quantum-ml
pip install qiskit qiskit-aer qiskit-machine-learning
pip install qiskit-ibm-runtime
pip install torch scikit-learn pandas numpy matplotlib
pip install tensorboard

Don't have to do it this way but it's a ctrl-c ctrl-v setup to just start. If their are more systems needed add them to the list then let us know.



## VQNN (Matthew)

Files:
- `data.py` – `load_data()`: the same pipeline as `quantum-ml.py` (same splits/seed), but importable. Returns `X_train/X_val/X_test` (4 PCA features scaled to [-π, π]) and `y_*`.
- `vqnn.py` – the model. `VQNNConfig` holds the hyperparameters; `train_vqnn(config, data)` trains one config and returns `(model, history)`.
- `run_vqnn.py` – command line wrapper to train a single config.

Circuit (4 qubits): `RY(x_i)` encoding → `depth` × [RY+RZ on every qubit, then entanglement] → final RY layer → measure ⟨Z⟩ on each qubit → `Linear(4,1)` → logit. Loss = BCE, optimizer = Adam.
`python run_vqnn.py --draw --depth 2` prints the circuit.

### Train one config
```
conda activate quantum-ml
python run_vqnn.py --depth 2 --entanglement linear --lr 0.01 --epochs 30
```
Saves `results/<name>_history.json` (per-epoch train_loss, val_loss, val_accuracy, epoch_time_s, total time, test accuracy) and `results/<name>.pt` (trained weights).
Ideal simulator ≈ 17 s/epoch for depth 1 on a laptop, so deeper circuits / many configs take a while.

### Knobs for the hyperparameter sweep (Derek)
| field | values from proposal | notes |
|---|---|---|
| `depth` | 1, 2, 3 | ansatz layers |
| `entanglement` | `"none"`, `"linear"` | `"circular"` also available |
| `learning_rate` | 0.01, 0.001 | Adam |
| `epochs`, `batch_size`, `seed` | | |

The sweep loop, picking the best two configs, and plots are not written yet. Minimal example:
```python
from data import load_data
from vqnn import VQNNConfig, train_vqnn
data = load_data()
model, hist = train_vqnn(VQNNConfig(depth=2, entanglement="none", learning_rate=0.001), data)
```

### Noise simulation / physical qubits (Derek, Jared)
Any model can run on a different estimator + pass manager. `initial_layout` pins the 4 logical qubits to specific physical qubits (observables are remapped automatically):
```python
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from qiskit.transpiler import generate_preset_pass_manager
from vqnn import load_model, evaluate

fake = FakeBrisbane()
pm = generate_preset_pass_manager(optimization_level=1, backend=fake, initial_layout=[37, 38, 39, 40])
est = EstimatorV2.from_backend(AerSimulator.from_backend(fake))      # noisy simulator
model = load_model("results/d1_linear_lr0.01.pt", estimator=est, pass_manager=pm)
print(evaluate(model, data["X_test"], data["y_test"]))
```
For real hardware, swap in `qiskit_ibm_runtime.EstimatorV2(mode=backend)` and a pass manager built from the real backend. `train_vqnn(..., estimator=est, pass_manager=pm)` also works for noise-aware training (slow).
