# Print resource estimates and save them as a report-ready CSV

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.classical import classical_pca
from qpca.data import (
    DatasetName,
    covariance_density_matrix,
    density_matrix_eigenvalues,
    load_dataset,
)
from qpca.density_matrix_exp import (
    density_matrix_exponentiation,
    exact_density_matrix_evolution,
    trace_distance,
)
from qpca.metrics import counting_qubits_for_precision, phase_resolution


def resource_row(dataset: DatasetName) -> dict[str, str | int | float]:
    features, _, _ = load_dataset(dataset)
    observations, dimensions = features.shape
    covariance_eigenvalues, _ = classical_pca(features)
    rho = covariance_density_matrix(features)
    density_eigenvalues = density_matrix_eigenvalues(rho)
    randomized_components = min(10, dimensions - 1, observations - 1)
    randomized_oversamples = 10
    randomized_power_iterations = 2
    randomized_sketch_size = min(
        dimensions, randomized_components + randomized_oversamples
    )

    probe = np.zeros(dimensions, dtype=complex)
    probe[0] = 1.0
    sigma = np.outer(probe, probe.conj())

    evolution_time = 0.8 * 2.0 * np.pi / density_eigenvalues[0]
    target_error = 0.01
    phase_qubits = counting_qubits_for_precision(evolution_time, target_error)
    exact = exact_density_matrix_evolution(rho, sigma, evolution_time)
    dme_steps = 128
    max_dme_steps = 131_072
    dme_error = float("inf")
    while dme_steps <= max_dme_steps:
        dme_error = trace_distance(
            density_matrix_exponentiation(rho, sigma, evolution_time, dme_steps),
            exact,
        )
        if dme_error <= target_error:
            break
        dme_steps *= 2
    else:
        raise RuntimeError(
            f"DME did not reach trace distance {target_error} "
            f"within {max_dme_steps} simulated copies"
        )

    return {
        "dataset": dataset,
        "observations": observations,
        "features": dimensions,
        "features_standardized": "yes" if dataset == "wine" else "no",
        "pc1_variance_explained_percent": (
            float(covariance_eigenvalues[0] / covariance_eigenvalues.sum() * 100.0)
        ),
        "classical_covariance_storage_elements": dimensions**2,
        "classical_covariance_work_estimate_n_times_d_squared": (
            observations * dimensions**2
        ),
        "dense_pca_arithmetic_operation_proxy_n_d2_plus_d3": (
            observations * dimensions**2 + dimensions**3
        ),
        "classical_eigendecomposition_complexity": "O(d^3)",
        "randomized_pca_components": randomized_components,
        "randomized_pca_oversamples": randomized_oversamples,
        "randomized_pca_power_iterations": randomized_power_iterations,
        "randomized_pca_sketch_size": randomized_sketch_size,
        "randomized_pca_arithmetic_operation_proxy": (
            observations
            * dimensions
            * randomized_sketch_size
            * (randomized_power_iterations + 1)
        ),
        "quantum_system_qubits": math.ceil(math.log2(dimensions)),
        "qpe_phase_register_qubits": phase_qubits,
        "qpe_eigenvalue_grid_spacing": phase_resolution(
            evolution_time, phase_qubits
        ),
        "dme_copies_for_target_trace_distance": dme_steps,
        "measured_dme_trace_distance": dme_error,
        "target_trace_distance": target_error,
        "assumptions": (
            "Idealized NumPy simulation; excludes state preparation, QRAM/data "
            "loading, repetitions, hardware noise, and error correction. System "
            "register is padded to the next power-of-two capacity. Classical "
            "operation proxies use n*d^2+d^3 for dense PCA and n*d*ell*(q+1) "
            "for randomized SVD; ell is the sketch size. These operation "
            "proxies are not directly comparable to quantum copies or qubits."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare classical and idealized quantum resources."
    )
    parser.add_argument(
        "--dataset",
        choices=("iris", "wine", "digits", "both", "all"),
        default="iris",
        help="'both' compares Iris/Wine; 'all' includes Digits as well.",
    )
    args = parser.parse_args()
    if args.dataset == "both":
        datasets: tuple[DatasetName, ...] = ("iris", "wine")
    elif args.dataset == "all":
        datasets = ("iris", "wine", "digits")
    elif args.dataset == "iris":
        datasets = ("iris",)
    elif args.dataset == "wine":
        datasets = ("wine",)
    else:
        datasets = ("digits",)

    rows = [resource_row(dataset) for dataset in datasets]
    for row in rows:
        print(
            f"{str(row['dataset']).title()} size: "
            f"n={row['observations']} observations, d={row['features']} features"
        )
        if row["features_standardized"] == "yes":
            print("  Features are standardized to zero mean and unit variance.")
        print("Classical PCA (dense implementation):")
        print(
            "  covariance storage: "
            f"{row['classical_covariance_storage_elements']} real numbers (O(d^2))"
        )
        print(
            "  covariance work: approximately n*d^2 = "
            f"{row['classical_covariance_work_estimate_n_times_d_squared']}"
        )
        print(
            "  eigendecomposition work: "
            f"{row['classical_eigendecomposition_complexity']}"
        )
        print(
            "  dense PCA arithmetic proxy (n*d^2 + d^3): "
            f"{row['dense_pca_arithmetic_operation_proxy_n_d2_plus_d3']}"
        )
        print(
            "  randomized top-k PCA arithmetic proxy "
            "(n*d*ell*(q+1)): "
            f"{row['randomized_pca_arithmetic_operation_proxy']} "
            f"(k={row['randomized_pca_components']}, "
            f"ell={row['randomized_pca_sketch_size']}, "
            f"q={row['randomized_pca_power_iterations']})"
        )
        print("Idealized qPCA simulation:")
        print(
            "  system register: "
            f"{row['quantum_system_qubits']} qubits"
        )
        print(
            f"  phase register: {row['qpe_phase_register_qubits']} qubits "
            "for grid spacing "
            f"{row['qpe_eigenvalue_grid_spacing']:.6f}"
        )
        print(
            f"  DME copies: {row['dme_copies_for_target_trace_distance']} "
            f"(measured error {row['measured_dme_trace_distance']:.4f}; "
            f"target <= {row['target_trace_distance']:.2f})"
        )
        print(
            f"  PC1 explains {row['pc1_variance_explained_percent']:.2f}% "
            "of the variance."
        )

    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.dataset}_resource_comparison.csv"
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV report to {output_path}")


if __name__ == "__main__":
    main()
