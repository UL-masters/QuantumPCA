# Classical covariance PCA helpers

import numpy as np
from numpy.typing import ArrayLike, NDArray


def covariance_matrix(data: ArrayLike, *, center: bool = True) -> NDArray[np.float64]:
    """Return the sample covariance matrix for row-wise observations."""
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
    if center:
        observations = observations - observations.mean(axis=0)

    covariance = observations.T @ observations / (observations.shape[0] - 1)
    return (covariance + covariance.T) / 2.0


def classical_pca(
    data: ArrayLike, *, center: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return covariance eigenvalues and eigenvectors in descending order."""
    covariance = covariance_matrix(data, center=center)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    return eigenvalues, eigenvectors[:, order]