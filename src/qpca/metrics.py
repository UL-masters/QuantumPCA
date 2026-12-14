# Small resource estimates used in the classical-versus-quantum experiment

import math

import numpy as np


def phase_resolution(evolution_time: float, n_counting_qubits: int) -> float:
    """Return the eigenvalue spacing of an ideal QPE phase register."""
    if not np.isfinite(evolution_time) or evolution_time <= 0.0:
        raise ValueError("evolution_time must be finite and positive")
    if (
        isinstance(n_counting_qubits, bool)
        or not isinstance(n_counting_qubits, (int, np.integer))
        or n_counting_qubits < 1
    ):
        raise ValueError("n_counting_qubits must be a positive integer")
    return float(2.0 * np.pi / (evolution_time * (1 << int(n_counting_qubits))))


def counting_qubits_for_precision(
    evolution_time: float, target_eigenvalue_spacing: float
) -> int:
    """Return the minimum QPE register size for the requested grid spacing."""
    if not np.isfinite(evolution_time) or evolution_time <= 0.0:
        raise ValueError("evolution_time must be finite and positive")
    if (
        not np.isfinite(target_eigenvalue_spacing)
        or target_eigenvalue_spacing <= 0.0
    ):
        raise ValueError("target_eigenvalue_spacing must be finite and positive")
    required_bins = 2.0 * np.pi / (evolution_time * target_eigenvalue_spacing)
    return max(1, math.ceil(math.log2(required_bins)))