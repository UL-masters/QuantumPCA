# Simulate finite-register QPE probabilities for a dataset covariance matrix

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.data import (
    DatasetName,
    covariance_density_matrix,
    density_matrix_eigenvalues,
    load_dataset,
)
from qpca.metrics import phase_resolution
from qpca.qpe import (
    qpe_eigenvalue_probabilities,
    qpe_mode_estimates,
    qpe_register_distribution,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run idealized QPE on a dataset covariance matrix."
    )
    parser.add_argument(
        "--dataset", choices=("iris", "wine", "digits"), default="iris"
    )
    args = parser.parse_args()
    dataset: DatasetName = args.dataset

    features, _, _ = load_dataset(dataset)
    rho = covariance_density_matrix(features)
    eigenvalues = density_matrix_eigenvalues(rho)

    counting_qubits = 8
    evolution_time = 0.8 * 2.0 * np.pi / eigenvalues[0]
    estimates = qpe_mode_estimates(
        eigenvalues, counting_qubits, evolution_time
    )
    conditional = qpe_eigenvalue_probabilities(
        eigenvalues, counting_qubits, evolution_time
    )
    probabilities = qpe_register_distribution(
        eigenvalues, eigenvalues, counting_qubits, evolution_time
    )
    resolution = phase_resolution(evolution_time, counting_qubits)

    print(f"Counting qubits: {counting_qubits}")
    print(f"Evolution time: {evolution_time:.4f}")
    print(f"Eigenvalue grid spacing: {resolution:.6f}")
    print("Conditional phase estimate for each eigenstate:")
    print("  true eigenvalue    estimated value    absolute error")
    for actual, estimate in zip(eigenvalues, estimates):
        print(f"  {actual:14.6f}    {estimate:15.6f}    {abs(actual - estimate):14.6f}")

    rng = np.random.default_rng(42)
    outcomes = rng.choice(probabilities.size, size=10_000, p=probabilities)
    measured_values = outcomes * resolution
    print(
        "10,000 mixed-state QPE shots: "
        f"mean estimate={measured_values.mean():.6f}, "
        f"distinct bins={np.unique(outcomes).size}"
    )

    centers = np.arange(probabilities.size) * resolution
    colors = plt.get_cmap("tab20")(np.arange(eigenvalues.size))
    figure, (conditioned_axis, mixed_axis) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True
    )
    figure.suptitle(
        f"{dataset.title()} qPCA: resolving modes versus sampling them"
    )
    if eigenvalues.size <= 16:
        for index, (value, color) in enumerate(zip(eigenvalues, colors)):
            conditioned_axis.plot(
                centers,
                conditional[index],
                color=color,
                label=f"eigenvalue {value:.4f}",
            )
            for axis in (conditioned_axis, mixed_axis):
                axis.axvline(value, color=color, linestyle="--", alpha=0.65)

        conditioned_axis.set(
            title="Conditioned on each eigenstate (each curve sums to 1)",
            ylabel="Conditional probability",
        )
        conditioned_axis.legend()
        conditioned_axis.grid(axis="y", alpha=0.2)
    else:
        image = conditioned_axis.imshow(
            conditional,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(
                centers[0] - resolution / 2.0,
                centers[-1] + resolution / 2.0,
                -0.5,
                eigenvalues.size - 0.5,
            ),
        )
        conditioned_axis.set(
            title="Conditional QPE probabilities by eigenstate",
            ylabel="Eigenstate index (descending eigenvalue)",
        )
        figure.colorbar(image, ax=conditioned_axis, label="Probability")

    positive = probabilities > 0.0
    mixed_axis.bar(
        centers[positive],
        probabilities[positive],
        width=resolution * 0.9,
        color="slateblue",
    )
    mixed_axis.set_yscale("log")
    mixed_axis.set(
        title="Actual mixed-state output (weighted by eigenvalues; log scale)",
        xlabel="Estimated normalized covariance eigenvalue",
        ylabel="Probability",
    )
    mixed_axis.grid(axis="y", which="both", alpha=0.2)
    figure.tight_layout()
    output_dir = Path(__file__).parent / "figures" / f"{dataset}_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset}_qpe_distribution.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
