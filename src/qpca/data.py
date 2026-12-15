# Data preparation helpers for covariance-matrix qPCA

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import StandardScaler


DatasetName = Literal["iris", "wine"]


def load_dataset(
    name: DatasetName,
) -> tuple[
    NDArray[np.float64], NDArray[np.int64], tuple[str, ...]
]:
    """Load a supported dataset; standardize Wine's differently scaled features."""
    if name == "iris":
        dataset = load_iris()
        features = np.asarray(dataset.data, dtype=np.float64)
    elif name == "wine":
        dataset = load_wine()
        features = StandardScaler().fit_transform(dataset.data)
    else:
        raise ValueError(f"unsupported dataset {name!r}; choose 'iris' or 'wine'")

    return (
        np.asarray(features, dtype=np.float64),
        np.asarray(dataset.target, dtype=np.int64),
        tuple(str(class_name) for class_name in dataset.target_names),
    )


def load_iris_dataset() -> tuple[
    NDArray[np.float64], NDArray[np.int64], tuple[str, ...]
]:
    """Load Iris features, integer labels, and class names."""
    return load_dataset("iris")


def covariance_density_matrix(
    data: ArrayLike, *, center: bool = True
) -> NDArray[np.float64]:
    """Return a trace-one covariance matrix from row-wise observations.

    Rows are observations and columns are features. By default, the feature
    means are subtracted before forming ``X.T @ X``. Dividing by the trace
    preserves the covariance eigenvectors and makes the result a density
    matrix suitable for density-matrix exponentiation.

    Raises:
        ValueError: If the input is not a finite 2D dataset with nonzero
            total variance.
    """
    observations = np.asarray(data)
    if observations.ndim != 2 or observations.shape[0] < 2:
        raise ValueError("data must be a 2D array with at least two observations")
    if observations.shape[1] < 1:
        raise ValueError("data must contain at least one feature")
    if not np.issubdtype(observations.dtype, np.number):
        raise ValueError("data must contain numeric values")
    if np.iscomplexobj(observations):
        raise ValueError("data must contain real-valued observations")

    observations = np.asarray(observations, dtype=np.float64)
    if not np.all(np.isfinite(observations)):
        raise ValueError("data must contain only finite values")

    centered = observations - observations.mean(axis=0) if center else observations
    covariance = centered.T @ centered
    trace = float(np.trace(covariance))
    if not np.isfinite(trace) or trace <= 0.0:
        raise ValueError("data must have nonzero total variance")

    density_matrix = covariance / trace
    return (density_matrix + density_matrix.T) / 2.0