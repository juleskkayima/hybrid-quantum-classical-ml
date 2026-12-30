"""Dataset loading and leakage-safe preprocessing."""
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class IrisData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    class_names: list[str]


def load_iris_data(test_size: float = 0.30, random_state: int = 42) -> IrisData:
    """Load Iris, split it stratified, and fit preprocessing on training data only."""
    dataset = load_iris()
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.target,
    )

    standardizer = StandardScaler()
    X_train_standard = standardizer.fit_transform(X_train_raw)
    X_test_standard = standardizer.transform(X_test_raw)

    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train = angle_scaler.fit_transform(X_train_standard)
    X_test = angle_scaler.transform(X_test_standard)

    # Keep all encoded angles within the valid [0, pi] interval.
    X_train = np.clip(X_train, 0.0, np.pi)
    X_test = np.clip(X_test, 0.0, np.pi)

    return IrisData(
        X_train=X_train.astype(float),
        X_test=X_test.astype(float),
        y_train=y_train.astype(int),
        y_test=y_test.astype(int),
        class_names=list(dataset.target_names),
    )
