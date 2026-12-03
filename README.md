NGL, never made a readme so here's all the install stuff so yall can get started.

Run all of this in the terminal: 
conda create -n quantum-ml python=3.11
conda activate quantum-ml
pip install qiskit qiskit-aer qiskit-machine-learning
pip install qiskit-ibm-runtime
pip install torch scikit-learn pandas numpy matplotlib
pip install tensorboard

Don't have to do it this way but it's a ctrl-c ctrl-v setup to just start. If their are more systems needed add them to the list then let us know.

## Run the local classifier

From this repo with `quantum-ml` activated:

```bash
python quantum-ml.py --epochs 8
```

This trains a four-qubit variational classifier on the Wisconsin Breast Cancer dataset using Qiskit Aer (CPU statevector simulation). The script prints per-epoch training loss and validation accuracy, then reports final validation/test accuracy and a classical MLP baseline on the same four PCA features. All preprocessing is fitted on the training split only; the best quantum weights are selected using validation accuracy before the test set is evaluated. No IBM credentials or hardware are needed.

Quick smoke test: `python quantum-ml.py --epochs 1 --max-train 16 --depth 1`

Try other configurations using `--depth 1|2|3`, `--entanglement none|linear`, and `--learning-rate 0.01` (or `0.001`). For later hardware inference, save the selected parameters with `--save-weights weights/best.npz`. This script uses ideal, noiseless simulation; it does not yet implement finite-shot/noisy simulation or IBM hardware inference.

