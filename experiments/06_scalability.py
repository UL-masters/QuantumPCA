# Study QPE accuracy as feature count and leading-eigenvalue gap change

import csv
import math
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
from qpca.qpe import qpe_eigenvalue_probabilities
from qpca.scalability import controlled_spectrum


DATASETS: tuple[DatasetName, ...] = ("iris", "wine", "digits")
DIMENSIONS = (4, 8, 16, 32, 64)
COUNTING_QUBITS = (3, 5, 8)
GAPS = (0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001)
FIXED_DIMENSION_GAP = 0.2
GAP_STUDY_DIMENSION = 16


def analyze_spectrum(
    study: str,
    spectrum_name: str,
    eigenvalues: np.ndarray,
    observations: int | None = None,
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    dimension = eigenvalues.size
    evolution_time = 0.8 * 2.0 * np.pi / eigenvalues[0]
    eigenvalue_gap = float(eigenvalues[0] - eigenvalues[1])

    for qubits in COUNTING_QUBITS:
        probabilities = qpe_eigenvalue_probabilities(
            eigenvalues, qubits, evolution_time
        )
        spacing = phase_resolution(evolution_time, qubits)
        estimates = np.argmax(probabilities, axis=1) * spacing
        errors = np.abs(estimates - eigenvalues)
        leading_pair_overlap = float(
            np.minimum(probabilities[0], probabilities[1]).sum()
        )
        rows.append(
            {
                "study": study,
                "spectrum": spectrum_name,
                "observations": observations if observations is not None else "",
                "features": dimension,
                "system_register_qubits": math.ceil(math.log2(dimension)),
                "counting_register_qubits": qubits,
                "phase_grid_spacing": spacing,
                "leading_eigenvalue_gap": eigenvalue_gap,
                "max_absolute_eigenvalue_error": float(errors.max()),
                "leading_pair_max_absolute_error": float(errors[:2].max()),
                "leading_pair_distribution_overlap": leading_pair_overlap,
            }
        )
    return rows


def main() -> None:
    rows: list[dict[str, str | int | float]] = []

    for dimension in DIMENSIONS:
        spectrum = controlled_spectrum(dimension, FIXED_DIMENSION_GAP)
        rows.extend(
            analyze_spectrum(
                "dimension",
                f"synthetic-{dimension}",
                spectrum,
            )
        )

    dataset_features: dict[DatasetName, int] = {}
    for dataset in DATASETS:
        features, _, _ = load_dataset(dataset)
        dataset_features[dataset] = features.shape[1]
        rows.extend(
            analyze_spectrum(
                "dataset",
                dataset,
                density_matrix_eigenvalues(covariance_density_matrix(features)),
                observations=features.shape[0],
            )
        )

    for gap in GAPS:
        spectrum = controlled_spectrum(GAP_STUDY_DIMENSION, gap)
        rows.extend(
            analyze_spectrum(
                "eigengap",
                f"gap-{gap:g}",
                spectrum,
            )
        )

    figure, (dimension_axis, dataset_axis, gap_axis) = plt.subplots(
        1, 3, figsize=(16, 4.8)
    )
    dimension_rows = [row for row in rows if row["study"] == "dimension"]
    synthetic_rows = [
        row for row in dimension_rows if str(row["spectrum"]).startswith("synthetic-")
    ]

    for qubits in COUNTING_QUBITS:
        series = sorted(
            (
                row
                for row in synthetic_rows
                if row["counting_register_qubits"] == qubits
            ),
            key=lambda row: row["features"],
        )
        dimension_axis.plot(
            [row["features"] for row in series],
            [row["max_absolute_eigenvalue_error"] for row in series],
            marker="o",
            label=f"Synthetic, {qubits} counting qubits",
        )

    dimension_axis.set_xscale("log", base=2)
    dimension_axis.set_xticks(
        DIMENSIONS,
        labels=[str(dimension) for dimension in DIMENSIONS],
    )
    dimension_axis.minorticks_off()
    dimension_axis.set(
        title="Eigenvalue error as feature count grows",
        xlabel="Number of features",
        ylabel="Maximum absolute eigenvalue error",
    )
    dimension_axis.grid(alpha=0.3)
    dimension_axis.legend(fontsize="small")

    dataset_rows = [row for row in rows if row["study"] == "dataset"]
    for dataset in DATASETS:
        series = [
            next(
                row
                for row in dataset_rows
                if row["spectrum"] == dataset
                and row["counting_register_qubits"] == qubits
            )
            for qubits in COUNTING_QUBITS
        ]
        dataset_axis.plot(
            COUNTING_QUBITS,
            [row["max_absolute_eigenvalue_error"] for row in series],
            marker="o",
            label=f"{dataset.title()} ({dataset_features[dataset]} features)",
        )

    dataset_axis.set(
        title="QPE error by real dataset",
        xlabel="Counting-register qubits",
        ylabel="Maximum absolute eigenvalue error",
        xticks=COUNTING_QUBITS,
    )
    dataset_axis.grid(alpha=0.3)
    dataset_axis.legend(fontsize="small")

    gap_rows = [row for row in rows if row["study"] == "eigengap"]
    for qubits in COUNTING_QUBITS:
        series = sorted(
            (
                row
                for row in gap_rows
                if row["counting_register_qubits"] == qubits
            ),
            key=lambda row: row["leading_eigenvalue_gap"],
        )
        gap_axis.plot(
            [row["leading_eigenvalue_gap"] for row in series],
            [row["leading_pair_distribution_overlap"] for row in series],
            marker="o",
            label=f"{qubits} counting qubits",
        )

    gap_axis.set(
        title="How well QPE distinguishes the leading pair",
        xlabel="Leading eigenvalue gap (smaller is harder)",
        ylabel="Overlap of conditional QPE distributions",
        xscale="log",
        ylim=(-0.03, 1.03),
    )
    gap_axis.invert_xaxis()
    gap_axis.grid(alpha=0.3)
    gap_axis.legend()
    figure.tight_layout()

    figures_dir = Path(__file__).parent / "figures" / "dataset_comparison"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figures_dir / "qpca_scalability.png"
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "qpca_scalability.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        "Exact, shot-free QPE probabilities; state preparation and data-loading "
        "costs are not included."
    )
    for dataset in DATASETS:
        row = next(
            row
            for row in dataset_rows
            if row["spectrum"] == dataset
            and row["counting_register_qubits"] == COUNTING_QUBITS[0]
        )
        print(
            f"{dataset.title()}: {row['observations']} observations, "
            f"{row['features']} features, "
            f"{row['system_register_qubits']} system-register qubits."
        )
    print(f"Saved plot to {figure_path}")
    print(f"Saved report-ready CSV to {csv_path}")


if __name__ == "__main__":
    main()
