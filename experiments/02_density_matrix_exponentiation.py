# Compare density-matrix exponentiation with ideal evolution

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.data import DatasetName, covariance_density_matrix, load_dataset
from qpca.density_matrix_exp import (
    density_matrix_exponentiation,
    exact_density_matrix_evolution,
    trace_distance,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run density-matrix exponentiation on a dataset."
    )
    parser.add_argument(
        "--dataset", choices=("iris", "wine", "digits"), default="iris"
    )
    args = parser.parse_args()
    dataset: DatasetName = args.dataset

    features, _, _ = load_dataset(dataset)
    rho = covariance_density_matrix(features)
    probe = np.zeros(features.shape[1], dtype=complex)
    probe[0] = 1.0
    sigma = np.outer(probe, probe.conj())
    copy_counts = (4, 8, 16, 32, 64, 128)
    evolution_times = (0.25, 0.5, 1.0)

    figure, axis = plt.subplots(figsize=(7, 5))
    for t in evolution_times:
        ideal = exact_density_matrix_evolution(rho, sigma, t)
        errors = [
            trace_distance(
                density_matrix_exponentiation(rho, sigma, t, n_steps),
                ideal,
            )
            for n_steps in copy_counts
        ]
        axis.loglog(copy_counts, errors, marker="o", label=f"t = {t}")

    axis.set(
        title=f"{dataset.title()} density-matrix exponentiation error",
        xlabel="Number of copies (steps)",
        ylabel="Trace distance from ideal evolution",
    )
    axis.grid(True, which="both", linestyle=":", alpha=0.6)
    axis.legend(title="Evolution time")
    figure.tight_layout()

    output_dir = Path(__file__).parent / "figures" / f"{dataset}_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset}_dme_error_scaling.png"
    figure.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")
    plt.close(figure)


if __name__ == "__main__":
    main()
