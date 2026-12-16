# Classical covariance PCA helpers

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.linalg import eigsh
from sklearn.utils.extmath import randomized_svd


def _validated_observations(
    data: ArrayLike, *, center: bool
) -> NDArray[np.float64]:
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
    return observations


def covariance_matrix(data: ArrayLike, *, center: bool = True) -> NDArray[np.float64]:
    """Return the sample covariance matrix for row-wise observations."""
    observations = _validated_observations(data, center=center)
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


def iterative_topk_pca(
    data: ArrayLike, n_components: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute leading covariance eigenpairs with the iterative ARPACK solver."""
    covariance = covariance_matrix(data)
    dimensions = covariance.shape[0]
    if (
        isinstance(n_components, bool)
        or not isinstance(n_components, (int, np.integer))
        or n_components < 1
        or n_components >= dimensions
    ):
        raise ValueError(
            "n_components must be a positive integer smaller than "
            "the number of features"
        )

    eigenvalues, eigenvectors = eigsh(
        covariance, k=int(n_components), which="LA"
    )
    order = np.argsort(eigenvalues)[::-1]
    return np.maximum(eigenvalues[order], 0.0), eigenvectors[:, order]


def randomized_pca(
    data: ArrayLike,
    n_components: int,
    *,
    n_oversamples: int = 10,
    n_iter: int = 5,
    random_state: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Approximate the leading covariance eigenpairs with randomized SVD."""
    observations = _validated_observations(data, center=True)
    if (
        isinstance(n_components, bool)
        or not isinstance(n_components, (int, np.integer))
        or n_components < 1
        or n_components > min(observations.shape)
    ):
        raise ValueError(
            "n_components must be a positive integer no larger than "
            "the smaller data dimension"
        )
    if (
        isinstance(n_oversamples, bool)
        or not isinstance(n_oversamples, (int, np.integer))
        or n_oversamples < 0
    ):
        raise ValueError("n_oversamples must be a non-negative integer")
    if (
        isinstance(n_iter, bool)
        or not isinstance(n_iter, (int, np.integer))
        or n_iter < 0
    ):
        raise ValueError("n_iter must be a non-negative integer")

    _, singular_values, components = randomized_svd(
        observations,
        n_components=int(n_components),
        n_oversamples=int(n_oversamples),
        n_iter=int(n_iter),
        random_state=random_state,
    )
    eigenvalues = singular_values**2 / (observations.shape[0] - 1)
    return eigenvalues, components.T
