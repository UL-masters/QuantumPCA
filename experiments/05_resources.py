# Print transparent resource estimates for Iris classical PCA and qPCA

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.classical import classical_pca
from qpca.data import covariance_density_matrix, load_iris_dataset
from qpca.density_matrix_exp import (
    density_matrix_exponentiation,
    exact_density_matrix_evolution,
    trace_distance,
)
from qpca.metrics import counting_qubits_for_precision, phase_resolution


def main() -> None:
    features, _, _ = load_iris_dataset()
    observations, dimensions = features.shape
    eigenvalues, _ = classical_pca(features)
    rho = covariance_density_matrix(features)
    probe = np.zeros(dimensions, dtype=complex)
    probe[0] = 1.0
    sigma = np.outer(probe, probe.conj())

    evolution_time = 0.8 * 2.0 * np.pi / eigenvalues[0]
    target_spacing = 0.01
    phase_qubits = counting_qubits_for_precision(evolution_time, target_spacing)
    exact = exact_density_matrix_evolution(rho, sigma, evolution_time)
    dme_steps = next(
        steps
        for steps in range(1, 2049)
        if trace_distance(
            density_matrix_exponentiation(rho, sigma, evolution_time, steps),
            exact,
        )
        <= target_spacing
    )

    print(f"Iris size: n={observations} observations, d={dimensions} features")
    print("Classical PCA (dense implementation):")
    print(f"  covariance storage: {dimensions**2} real numbers (O(d^2))")
    print(f"  covariance work: approximately n*d^2 = {observations * dimensions**2}")
    print(f"  eigendecomposition work: O(d^3), here d={dimensions}")
    print("Idealized qPCA simulation:")
    print(
        f"  system register: ceil(log2(d)) = {math.ceil(math.log2(dimensions))} qubits"
    )
    print(
        f"  phase register: {phase_qubits} qubits for grid spacing "
        f"{phase_resolution(evolution_time, phase_qubits):.6f}"
    )
    print(
        f"  DME copies in this simulation: {dme_steps} "
        f"for trace-distance error <= {target_spacing}"
    )
    print("  state preparation, QRAM/data loading, repetitions, and hardware noise")
    print("  are not included; there is no practical quantum speedup for Iris.")


if __name__ == "__main__":
    main()
