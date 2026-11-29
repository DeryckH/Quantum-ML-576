from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import numpy as np
#Setting up the data
data = load_breast_cancer()

X = data.data
y = data.target

scalar = StandardScaler()

# 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Split remaining 30% into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

X_train_norm = scalar.fit_transform(X_train)
X_val_norm = scalar.transform(X_val)
X_test_norm = scalar.transform(X_test)

pca = PCA(n_components=4)

X_train_pca = pca.fit_transform(X_train_norm)
X_val_pca = pca.transform(X_val_norm)
X_test_pca = pca.transform(X_test_norm)

angle_scaler = MinMaxScaler(
    feature_range=(-np.pi, np.pi),
    clip=True
)

X_train_angle = angle_scaler.fit_transform(X_train_pca)
X_val_angle = angle_scaler.transform(X_val_pca)
X_test_angle = angle_scaler.transform(X_test_pca)