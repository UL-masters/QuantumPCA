# Compare QPE accuracy for well-separated, close, and small eigenvalues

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
from qpca.qpe import qpe_mode_estimates


SPECTRA = {
    "well-separated": np.array([0.70, 0.20, 0.09, 0.01]),
    "close": np.array([0.26, 0.25, 0.25, 0.24]),
    "small tail": np.array([0.995, 0.004, 0.0009, 0.0001]),
}
COUNTING_QUBITS = (3, 5, 8)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare QPE accuracy for synthetic spectra and a dataset."
    )
    parser.add_argument(
        "--dataset", choices=("iris", "wine", "digits"), default="iris"
    )
    args = parser.parse_args()
    dataset: DatasetName = args.dataset

    features, _, _ = load_dataset(dataset)
    dataset_eigenvalues = density_matrix_eigenvalues(
        covariance_density_matrix(features)
    )
    spectra = {
        **SPECTRA,
        f"{dataset} data": dataset_eigenvalues,
    }

    figure, axis = plt.subplots(figsize=(7, 5))
    for name, eigenvalues in spectra.items():
        evolution_time = 0.8 * 2.0 * np.pi / eigenvalues[0]
        max_errors = []
        for qubits in COUNTING_QUBITS:
            estimates = qpe_mode_estimates(eigenvalues, qubits, evolution_time)
            errors = np.abs(estimates - eigenvalues)
            max_errors.append(float(errors.max()))
            print(
                f"{name:14s} | {qubits:2d} qubits | "
                f"grid={phase_resolution(evolution_time, qubits):.6f} | "
                f"max error={errors.max():.6f}"
            )
            if qubits == COUNTING_QUBITS[-1]:
                for actual, estimate in zip(eigenvalues, estimates):
                    print(f"    {actual:.6f} -> {estimate:.6f}")
        axis.plot(COUNTING_QUBITS, max_errors, marker="o", label=name)

    axis.set(
        title="QPE accuracy versus eigenvalue spectrum",
        xlabel="Counting-register qubits",
        ylabel="Maximum absolute eigenvalue error",
        xticks=COUNTING_QUBITS,
    )
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    output_dir = Path(__file__).parent / "figures" / f"{dataset}_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset}_qpe_accuracy.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
