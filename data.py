"""Importable version of the data pipeline in quantum-ml.py.

Same steps and same random_state, so the splits match exactly:
standardize -> PCA(4) -> MinMax scale to [-pi, pi] (angles for the circuit).

Usage:
    from data import load_data
    d = load_data()
    d["X_train"], d["y_train"], d["X_val"], d["y_val"], d["X_test"], d["y_test"]
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def load_data(n_components: int = 4, random_state: int = 42) -> dict:
    data = load_breast_cancer()
    X, y = data.data, data.target

    # 70% train, 15% val, 15% test (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    pca = PCA(n_components=n_components)
    X_train = pca.fit_transform(X_train)
    X_val = pca.transform(X_val)
    X_test = pca.transform(X_test)

    angle_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True)
    X_train = angle_scaler.fit_transform(X_train)
    X_val = angle_scaler.transform(X_val)
    X_test = angle_scaler.transform(X_test)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }
