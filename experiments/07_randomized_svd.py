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

from qpca.classical import classical_pca, iterative_topk_pca, randomized_pca
from qpca.data import DatasetName, load_dataset
from qpca.scalability import controlled_spectrum, data_with_covariance_spectrum


DATASETS: tuple[DatasetName, ...] = ("iris", "wine", "digits")
SYNTHETIC_SHAPES = ((2000, 128), (8000, 512), (16000, 1024))
REQUESTED_COMPONENTS = 10
RANDOM_STATE = 42
N_OVERSAMPLES = 10
N_ITER = 2
REPEATS = 3
SWEEP_DIMENSIONS = (16, 64, 256)
SWEEP_GAPS = (0.2, 0.05, 0.01, 0.001)
SWEEP_POWER_ITERATIONS = (0, 1, 2, 4)
SWEEP_OVERSAMPLES = 2
SWEEP_SEEDS = (31, 47, 59)
SWEEP_MARKERS = {0: "o", 1: "s", 2: "^", 4: "D"}
ARITHMETIC_FLOP_PROXY = "n*d*ell*(q+1); ell=min(d,k+p)"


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
    components = min(REQUESTED_COMPONENTS, dimensions - 1, observations - 1)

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

    def run_iterative() -> tuple[np.ndarray, np.ndarray]:
        return iterative_topk_pca(features, components)

    with threadpool_limits(limits=1):
        run_exact()
        run_randomized()
        run_iterative()
        (exact_values, exact_vectors), exact_seconds = timed_median(run_exact)
        (randomized_values, randomized_vectors), randomized_seconds = timed_median(
            run_randomized
        )
        (iterative_values, iterative_vectors), iterative_seconds = timed_median(
            run_iterative
        )

    total_variance = float(exact_values.sum())
    exact_fraction = float(exact_values[:components].sum() / total_variance)
    randomized_fraction = float(randomized_values.sum() / total_variance)
    iterative_fraction = float(iterative_values.sum() / total_variance)

    def subspace_metrics(vectors: np.ndarray) -> tuple[float, float]:
        cosines = np.linalg.svd(
            exact_vectors[:, :components].T @ vectors,
            compute_uv=False,
        )
        cosines = np.clip(cosines, 0.0, 1.0)
        return (
            float(np.mean(cosines**2)),
            float(np.degrees(np.arccos(cosines.min()))),
        )

    randomized_similarity, randomized_angle = subspace_metrics(randomized_vectors)
    iterative_similarity, iterative_angle = subspace_metrics(iterative_vectors)
    sketch_size = min(dimensions, components + N_OVERSAMPLES)
    boundary_gap = float(exact_values[components - 1] - exact_values[components])

    return {
        "case": name,
        "observations": observations,
        "features": dimensions,
        "components": components,
        "top_k_boundary_eigengap": boundary_gap,
        "top_k_boundary_eigengap_fraction_of_total_variance": (
            boundary_gap / total_variance
        ),
        "exact_median_seconds": exact_seconds,
        "iterative_eigsh_median_seconds": iterative_seconds,
        "randomized_median_seconds": randomized_seconds,
        "iterative_over_randomized_runtime_ratio": iterative_seconds
        / randomized_seconds,
        "exact_top_k_variance_fraction": exact_fraction,
        "iterative_top_k_variance_fraction": iterative_fraction,
        "randomized_top_k_variance_fraction": randomized_fraction,
        "top_k_variance_fraction_difference": max(
            0.0, exact_fraction - randomized_fraction
        ),
        "iterative_mean_squared_subspace_cosine": iterative_similarity,
        "iterative_maximum_principal_angle_degrees": iterative_angle,
        "randomized_mean_squared_subspace_cosine": randomized_similarity,
        "randomized_maximum_principal_angle_degrees": randomized_angle,
        "dense_pca_operation_proxy_n_d2_plus_d3": (
            observations * dimensions**2 + dimensions**3
        ),
        "randomized_svd_operation_proxy": (
            observations * dimensions * sketch_size * (N_ITER + 1)
        ),
        "randomized_svd_sketch_size": sketch_size,
        "randomized_svd_power_iterations": N_ITER,
        "randomized_svd_oversamples": N_OVERSAMPLES,
        "timing_repetitions": REPEATS,
        "timing_blas_threads": 1,
        "operation_proxy_formula": ARITHMETIC_FLOP_PROXY,
    }


def accuracy_cost_sweep() -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    marker = SWEEP_MARKERS
    with threadpool_limits(limits=1):
        for dimensions in SWEEP_DIMENSIONS:
            observations = 4 * dimensions
            for gap in SWEEP_GAPS:
                eigenvalues = controlled_spectrum(dimensions, gap)
                data = data_with_covariance_spectrum(
                    eigenvalues,
                    observations,
                    random_state=RANDOM_STATE + dimensions,
                )
                exact_values, exact_vectors = iterative_topk_pca(data, 1)
                measured_gap = float(eigenvalues[0] - eigenvalues[1])
                del exact_values
                angles_by_iteration: dict[int, list[float]] = {
                    power_iterations: []
                    for power_iterations in SWEEP_POWER_ITERATIONS
                }

                for power_iterations in SWEEP_POWER_ITERATIONS:
                    for seed in SWEEP_SEEDS:
                        _, vectors = randomized_pca(
                            data,
                            1,
                            n_oversamples=SWEEP_OVERSAMPLES,
                            n_iter=power_iterations,
                            random_state=seed,
                        )
                        cosine = float(
                            np.clip(
                                abs(exact_vectors[:, 0] @ vectors[:, 0]),
                                0.0,
                                1.0,
                            )
                        )
                        angles_by_iteration[power_iterations].append(
                            float(np.degrees(np.arccos(cosine)))
                        )

                    sketch_size = min(dimensions, 1 + SWEEP_OVERSAMPLES)
                    rows.append(
                        {
                            "features": dimensions,
                            "observations": observations,
                            "target_rank": 1,
                            "leading_eigenvalue_gap": measured_gap,
                            "power_iterations": power_iterations,
                            "oversamples": SWEEP_OVERSAMPLES,
                            "sketch_size": sketch_size,
                            "randomized_svd_operation_proxy": (
                                observations
                                * dimensions
                                * sketch_size
                                * (power_iterations + 1)
                            ),
                            "median_max_principal_angle_degrees": median(
                                angles_by_iteration[power_iterations]
                            ),
                            "angle_std_degrees": float(
                                np.std(angles_by_iteration[power_iterations])
                            ),
                            "number_of_random_seeds": len(SWEEP_SEEDS),
                            "marker": marker[power_iterations],
                        }
                    )
    return rows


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
            f"eigsh={row['iterative_eigsh_median_seconds']:.6f}s, "
            f"randomized={row['randomized_median_seconds']:.6f}s | "
            f"randomized similarity="
            f"{row['randomized_mean_squared_subspace_cosine']:.5f}, "
            f"variance loss={row['top_k_variance_fraction_difference']:.3e}"
        )

    labels = [str(row["case"]) for row in rows]
    positions = np.arange(len(rows))
    figure, (runtime_axis, accuracy_axis) = plt.subplots(
        1, 2, figsize=(14, 5.5)
    )
    width = 0.27
    runtime_axis.bar(
        positions - width,
        [row["exact_median_seconds"] for row in rows],
        width,
        label="Full covariance PCA",
    )
    runtime_axis.bar(
        positions,
        [row["iterative_eigsh_median_seconds"] for row in rows],
        width,
        label="Top-k ARPACK eigsh",
    )
    runtime_axis.bar(
        positions + width,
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
        [row["iterative_maximum_principal_angle_degrees"] for row in rows],
        marker="s",
        label="Top-k ARPACK eigsh",
    )
    accuracy_axis.plot(
        positions,
        [row["randomized_maximum_principal_angle_degrees"] for row in rows],
        marker="o",
        label="Randomized SVD",
    )
    accuracy_axis.set(
        title="Largest principal angle from exact top-k subspace",
        ylabel="Degrees (0 = same subspace)",
        xticks=positions,
        xticklabels=labels,
    )
    accuracy_axis.tick_params(axis="x", labelrotation=35)
    accuracy_axis.grid(alpha=0.25)
    accuracy_axis.legend()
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
        writer = csv.DictWriter(
            csv_file, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    sweep_rows = accuracy_cost_sweep()
    sweep_figure, sweep_axes = plt.subplots(
        1, len(SWEEP_DIMENSIONS), figsize=(15, 5), sharey=True
    )
    gap_colors = plt.get_cmap("viridis")(
        np.linspace(0.12, 0.88, len(SWEEP_GAPS))
    )
    for axis, dimensions in zip(sweep_axes, SWEEP_DIMENSIONS):
        for gap, color in zip(SWEEP_GAPS, gap_colors):
            series = sorted(
                (
                    row
                    for row in sweep_rows
                    if row["features"] == dimensions
                    and np.isclose(
                        row["leading_eigenvalue_gap"], gap, rtol=1e-12, atol=1e-12
                    )
                ),
                key=lambda row: row["power_iterations"],
            )
            angles = np.asarray(
                [row["median_max_principal_angle_degrees"] for row in series]
            )
            standard_deviations = np.asarray(
                [row["angle_std_degrees"] for row in series]
            )
            axis.errorbar(
                [row["randomized_svd_operation_proxy"] for row in series],
                angles,
                yerr=np.vstack(
                    (
                        np.minimum(standard_deviations, angles),
                        standard_deviations,
                    )
                ),
                color=color,
                label=f"gap={gap:g}",
                capsize=2,
            )
            for row in series:
                axis.scatter(
                    row["randomized_svd_operation_proxy"],
                    row["median_max_principal_angle_degrees"],
                    color=color,
                    marker=SWEEP_MARKERS[int(row["power_iterations"])],
                )
        axis.set_yscale("symlog", linthresh=1e-4)
        axis.set_ylim(bottom=0.0)
        axis.set_xscale("log")
        axis.set(
            title=f"d={dimensions}, k=1",
            xlabel="Randomized-SVD operation proxy",
        )
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")
        axis.text(
            0.03,
            0.03,
            "Markers: q=0 (o), 1 (s), 2 (^), 4 (D)",
            transform=axis.transAxes,
            fontsize="x-small",
        )
    sweep_axes[0].set_ylabel("Median top-vector angle (degrees)")
    sweep_figure.suptitle(
        "Randomized SVD accuracy versus arithmetic cost\n"
        "Controlled spectra; markers denote q; error bars show seed standard deviation"
    )
    sweep_figure.tight_layout()
    sweep_figure_path = figures_dir / "randomized_svd_accuracy_cost.png"
    sweep_figure.savefig(sweep_figure_path, dpi=150)
    plt.close(sweep_figure)

    sweep_csv_path = results_dir / "randomized_svd_accuracy_cost.csv"
    with sweep_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=list(sweep_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sweep_rows)

    print(
        "Timings use one BLAS thread and are local machine measurements, "
        "not asymptotic guarantees. The cost sweep uses operation-count proxies."
    )
    print(f"Saved plot to {figure_path}")
    print(f"Saved report-ready CSV to {csv_path}")
    print(f"Saved accuracy-cost plot to {sweep_figure_path}")
    print(f"Saved accuracy-cost CSV to {sweep_csv_path}")


if __name__ == "__main__":
    main()
