# Idealized finite-register quantum phase-estimation probabilities

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validated_eigenvalues(eigenvalues: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(eigenvalues)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("eigenvalues must be a non-empty 1D array")
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError("eigenvalues must be real numbers")
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("eigenvalues must be finite and non-negative")
    return values


def _validated_register(
    n_counting_qubits: int, evolution_time: float
) -> tuple[int, float]:
    if (
        isinstance(n_counting_qubits, bool)
        or not isinstance(n_counting_qubits, (int, np.integer))
        or n_counting_qubits < 1
    ):
        raise ValueError("n_counting_qubits must be a positive integer")
    if not np.isfinite(evolution_time) or evolution_time <= 0.0:
        raise ValueError("evolution_time must be finite and positive")
    return int(n_counting_qubits), float(evolution_time)


def qpe_eigenvalue_probabilities(
    eigenvalues: ArrayLike, n_counting_qubits: int, evolution_time: float
) -> NDArray[np.float64]:
    """Return ideal QPE outcome probabilities, one row per eigenvalue.

    The simulated unitary has phase ``eigenvalue * evolution_time / (2*pi)``.
    Each row assumes the system register starts in that eigenvalue's
    eigenstate. Eigenvalues whose phase reaches one full turn are rejected
    because QPE would otherwise wrap them to a smaller, ambiguous value.
    """
    values = _validated_eigenvalues(eigenvalues)
    qubits, time = _validated_register(n_counting_qubits, evolution_time)
    if np.any(values * time >= 2.0 * np.pi):
        raise ValueError("eigenvalue phases must be less than one full turn")

    register_size = 1 << qubits
    phases = values * time / (2.0 * np.pi)
    outcomes = np.arange(register_size, dtype=np.float64) / register_size
    difference = phases[:, np.newaxis] - outcomes[np.newaxis, :]
    denominator = np.sin(np.pi * difference)
    probabilities = np.empty_like(difference)
    singular = np.isclose(denominator, 0.0, atol=1e-14, rtol=0.0)
    probabilities[singular] = 1.0
    regular = ~singular
    probabilities[regular] = (
        np.sin(np.pi * register_size * difference[regular])
        / (register_size * denominator[regular])
    ) ** 2
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def qpe_register_distribution(
    eigenvalues: ArrayLike,
    initial_weights: ArrayLike,
    n_counting_qubits: int,
    evolution_time: float,
) -> NDArray[np.float64]:
    """Return the phase-register distribution for a mixed eigenstate input."""
    values = _validated_eigenvalues(eigenvalues)
    weights = np.asarray(initial_weights)
    if (
        weights.shape != values.shape
        or not np.issubdtype(weights.dtype, np.number)
        or np.iscomplexobj(weights)
    ):
        raise ValueError("initial_weights must be real and match eigenvalues")
    weights = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("initial_weights must be finite and non-negative")
    if not np.isclose(weights.sum(), 1.0, atol=1e-10, rtol=0.0):
        raise ValueError("initial_weights must sum to one")

    conditional = qpe_eigenvalue_probabilities(
        values, n_counting_qubits, evolution_time
    )
    return weights @ conditional


def qpe_mode_estimates(
    eigenvalues: ArrayLike, n_counting_qubits: int, evolution_time: float
) -> NDArray[np.float64]:
    """Return the most probable eigenvalue estimate for each eigenstate."""
    values = _validated_eigenvalues(eigenvalues)
    probabilities = qpe_eigenvalue_probabilities(
        values, n_counting_qubits, evolution_time
    )
    outcomes = np.arange(probabilities.shape[1], dtype=np.float64)
    return outcomes[np.argmax(probabilities, axis=1)] * (
        2.0 * np.pi / (probabilities.shape[1] * evolution_time)
    )