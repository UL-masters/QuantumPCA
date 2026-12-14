"""Plot density-matrix exponentiation error against the number of copies."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.density_matrix_exp import (
    density_matrix_exponentiation,
    exact_density_matrix_evolution,
    trace_distance,
)


def main() -> None:
    rho = np.diag([0.7, 0.3]).astype(complex)
    sigma = np.full((2, 2), 0.5, dtype=complex)
    copy_counts = (4, 8, 16, 32, 64, 128, 256)
    evolution_times = (0.4, 0.8, 1.2)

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
        title="Density-matrix exponentiation error",
        xlabel="Number of copies (steps)",
        ylabel="Trace distance from ideal evolution",
    )
    axis.grid(True, which="both", linestyle=":", alpha=0.6)
    axis.legend(title="Evolution time")
    figure.tight_layout()

    output_path = Path(__file__).with_name("dme_error_scaling.png")
    figure.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
