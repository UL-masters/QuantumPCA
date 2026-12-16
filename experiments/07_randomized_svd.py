# Compare randomized SVD with exact covariance PCA

import csv
import sys
import time
from pathlib import Path
from statistics import median
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.classical import classical_pca, randomized_pca
from qpca.data import DatasetName, load_dataset


DATASETS: tuple[DatasetName, ...] = ("iris", "wine", "digits")
SYNTHETIC_SHAPES = ((2000, 128), (8000, 512), (16000, 1024))
REQUESTED_COMPONENTS = 10
RANDOM_STATE = 42
N_OVERSAMPLES = 10
N_ITER = 2
REPEATS = 3


def synthetic_data(
    observations: int, features: int, *, random_state: int
) -> np.ndarray:
    """Generate centered low-rank data with a small isotropic noise term."""
    rng = np.random.default_rng(random_state)
    rank = min(REQUESTED_COMPONENTS, observations - 1, features)
    loading_vectors, _ = np.linalg.qr(
        rng.normal(size=(features, rank)), mode="reduced"
    )
    component_scales = np.linspace(2.0, 0.5, rank)
    scores = rng.normal(size=(observations, rank)) * component_scales
    noise = 0.2 * rng.normal(size=(observations, features))
    return scores @ loading_vectors.T + noise


def timed_median(
    function: Callable[[], tuple[np.ndarray, np.ndarray]],
) -> tuple[tuple[np.ndarray, np.ndarray], float]:
    durations: list[float] = []
    result: tuple[np.ndarray, np.ndarray] | None = None
    for _ in range(REPEATS):
        started = time.perf_counter()
        result = function()
        durations.append(time.perf_counter() - started)
    if result is None:
        raise RuntimeError("benchmark did not execute")
    return result, median(durations)


def compare_case(
    name: str, features: np.ndarray
) -> dict[str, str | int | float]:
    observations, dimensions = features.shape
    components = min(REQUESTED_COMPONENTS, dimensions, observations - 1)

    def run_exact() -> tuple[np.ndarray, np.ndarray]:
        return classical_pca(features)

    def run_randomized() -> tuple[np.ndarray, np.ndarray]:
        return randomized_pca(
            features,
            components,
            n_oversamples=N_OVERSAMPLES,
            n_iter=N_ITER,
            random_state=RANDOM_STATE,
        )

    with threadpool_limits(limits=1):
        run_exact()
        run_randomized()
        (exact_values, exact_vectors), exact_seconds = timed_median(run_exact)
        (randomized_values, randomized_vectors), randomized_seconds = timed_median(
            run_randomized
        )

    total_variance = float(exact_values.sum())
    exact_fraction = float(exact_values[:components].sum() / total_variance)
    randomized_fraction = float(randomized_values.sum() / total_variance)
    subspace_cosines = np.linalg.svd(
        exact_vectors[:, :components].T @ randomized_vectors,
        compute_uv=False,
    )
    subspace_cosines = np.clip(subspace_cosines, 0.0, 1.0)
    mean_squared_cosine = float(np.mean(subspace_cosines**2))
    maximum_principal_angle = float(
        np.degrees(np.arccos(subspace_cosines.min()))
    )

    return {
        "case": name,
        "observations": observations,
        "features": dimensions,
        "components": components,
        "exact_median_seconds": exact_seconds,
        "randomized_median_seconds": randomized_seconds,
        "exact_over_randomized_runtime_ratio": exact_seconds / randomized_seconds,
        "exact_top_k_variance_fraction": exact_fraction,
        "randomized_top_k_variance_fraction": randomized_fraction,
        "top_k_variance_fraction_difference": max(
            0.0, exact_fraction - randomized_fraction
        ),
        "mean_squared_subspace_cosine": mean_squared_cosine,
        "maximum_principal_angle_degrees": maximum_principal_angle,
        "randomized_svd_power_iterations": N_ITER,
        "randomized_svd_oversamples": N_OVERSAMPLES,
        "timing_repetitions": REPEATS,
        "timing_blas_threads": 1,
    }


def main() -> None:
    cases: list[tuple[str, np.ndarray]] = []
    for dataset in DATASETS:
        features, _, _ = load_dataset(dataset)
        cases.append((dataset.title(), features))

    for index, (observations, dimensions) in enumerate(SYNTHETIC_SHAPES):
        cases.append(
            (
                f"Synthetic {observations}x{dimensions}",
                synthetic_data(
                    observations,
                    dimensions,
                    random_state=RANDOM_STATE + index,
                ),
            )
        )

    rows = [compare_case(name, features) for name, features in cases]
    for row in rows:
        print(
            f"{row['case']:22s} | n={row['observations']:5d}, "
            f"d={row['features']:3d}, k={row['components']:2d} | "
            f"exact={row['exact_median_seconds']:.6f}s, "
            f"randomized={row['randomized_median_seconds']:.6f}s | "
            f"subspace similarity={row['mean_squared_subspace_cosine']:.5f}, "
            f"variance loss={row['top_k_variance_fraction_difference']:.3e}"
        )

    labels = [str(row["case"]) for row in rows]
    positions = np.arange(len(rows))
    figure, (runtime_axis, accuracy_axis) = plt.subplots(
        1, 2, figsize=(14, 5.5)
    )
    width = 0.36
    runtime_axis.bar(
        positions - width / 2,
        [row["exact_median_seconds"] for row in rows],
        width,
        label="Exact covariance PCA",
    )
    runtime_axis.bar(
        positions + width / 2,
        [row["randomized_median_seconds"] for row in rows],
        width,
        label="Randomized SVD",
    )
    runtime_axis.set_yscale("log")
    runtime_axis.set(
        title="Median runtime (lower is faster)",
        ylabel="Seconds (log scale)",
        xticks=positions,
        xticklabels=labels,
    )
    runtime_axis.tick_params(axis="x", labelrotation=35)
    runtime_axis.grid(axis="y", which="both", alpha=0.25)
    runtime_axis.legend()

    accuracy_axis.plot(
        positions,
        [row["maximum_principal_angle_degrees"] for row in rows],
        marker="o",
    )
    accuracy_axis.set(
        title="Largest principal angle from exact top-k subspace",
        ylabel="Degrees (0 = same subspace)",
        xticks=positions,
        xticklabels=labels,
    )
    accuracy_axis.tick_params(axis="x", labelrotation=35)
    accuracy_axis.grid(alpha=0.25)
    figure.tight_layout()

    figures_dir = Path(__file__).parent / "figures" / "classical_baseline"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figures_dir / "randomized_svd_comparison.png"
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "randomized_svd_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        "Timings use one BLAS thread and are local machine measurements, "
        "not asymptotic guarantees."
    )
    print(f"Saved plot to {figure_path}")
    print(f"Saved report-ready CSV to {csv_path}")


if __name__ == "__main__":
    main()
