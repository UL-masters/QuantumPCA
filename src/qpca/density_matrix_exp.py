"""Density-matrix exponentiation using repeated partial-swap channels."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validated_density_matrix(matrix: ArrayLike, name: str) -> NDArray[np.complex128]:
    result = np.asarray(matrix, dtype=np.complex128)
    if result.ndim != 2 or result.shape[0] != result.shape[1] or result.shape[0] == 0:
        raise ValueError(f"{name} must be a square matrix")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(result, result.conj().T, atol=1e-10, rtol=0.0):
        raise ValueError(f"{name} must be Hermitian")

    eigenvalues = np.linalg.eigvalsh(result)
    if eigenvalues[0] < -1e-10:
        raise ValueError(f"{name} must be positive semidefinite")
    if not np.isclose(np.trace(result), 1.0, atol=1e-10, rtol=0.0):
        raise ValueError(f"{name} must have trace one")
    return result


def _validated_operator(operator: ArrayLike, dimension: int) -> NDArray[np.complex128]:
    result = np.asarray(operator, dtype=np.complex128)
    if result.shape != (dimension, dimension):
        raise ValueError("sigma must be a square matrix with the same dimension as rho")
    if not np.all(np.isfinite(result)):
        raise ValueError("sigma must contain only finite values")
    return result


def _apply_partial_swap(
    rho: NDArray[np.complex128],
    sigma: NDArray[np.complex128],
    delta_t: float,
) -> NDArray[np.complex128]:
    cosine = np.cos(delta_t)
    sine = np.sin(delta_t)
    commutator = rho @ sigma - sigma @ rho
    return (
        cosine**2 * sigma
        + sine**2 * np.trace(sigma) * rho
        - 1j * sine * cosine * commutator
    )


def partial_swap_step(
    rho: ArrayLike, sigma: ArrayLike, delta_t: float
) -> NDArray[np.complex128]:
    """Apply one exact partial-swap channel, tracing out the rho register.

    The returned matrix is
    ``cos(dt)^2 sigma + sin(dt)^2 Tr(sigma) rho
    - i sin(dt) cos(dt) [rho, sigma]``.
    For a density-matrix ``sigma``, its first-order expansion is
    ``sigma - i dt [rho, sigma] + O(dt**2)``.
    """
    rho_matrix = _validated_density_matrix(rho, "rho")
    sigma_matrix = _validated_operator(sigma, rho_matrix.shape[0])
    if not np.isfinite(delta_t):
        raise ValueError("delta_t must be finite")

    return _apply_partial_swap(rho_matrix, sigma_matrix, delta_t)


def density_matrix_exponentiation(
    rho: ArrayLike, sigma: ArrayLike, t: float, n_steps: int
) -> NDArray[np.complex128]:
    """Approximate ``exp(-i rho t) sigma exp(i rho t)`` using rho copies.

    Each of the ``n_steps`` partial-swap channels consumes one fresh copy of
    ``rho`` and uses ``delta_t = t / n_steps``.
    """
    rho_matrix = _validated_density_matrix(rho, "rho")
    result = _validated_operator(sigma, rho_matrix.shape[0])
    if not np.isfinite(t):
        raise ValueError("t must be finite")
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)):
        raise ValueError("n_steps must be a positive integer")
    if n_steps < 1:
        raise ValueError("n_steps must be a positive integer")

    delta_t = t / n_steps
    for _ in range(n_steps):
        result = _apply_partial_swap(rho_matrix, result, delta_t)
    return result


def exact_density_matrix_evolution(
    rho: ArrayLike, sigma: ArrayLike, t: float
) -> NDArray[np.complex128]:
    """Compute the ideal conjugation by ``exp(-i rho t)`` for comparison."""
    rho_matrix = _validated_density_matrix(rho, "rho")
    sigma_matrix = _validated_operator(sigma, rho_matrix.shape[0])
    if not np.isfinite(t):
        raise ValueError("t must be finite")

    eigenvalues, eigenvectors = np.linalg.eigh(rho_matrix)
    phases = np.exp(-1j * eigenvalues * t)
    unitary = (eigenvectors * phases) @ eigenvectors.conj().T
    return unitary @ sigma_matrix @ unitary.conj().T


def trace_distance(first: ArrayLike, second: ArrayLike) -> float:
    """Return half the trace norm of the difference of two matrices."""
    first_matrix = np.asarray(first, dtype=np.complex128)
    second_matrix = np.asarray(second, dtype=np.complex128)
    if first_matrix.shape != second_matrix.shape or first_matrix.ndim != 2:
        raise ValueError("matrices must have the same 2D shape")
    difference = first_matrix - second_matrix
    return float(0.5 * np.sum(np.linalg.svd(difference, compute_uv=False)))