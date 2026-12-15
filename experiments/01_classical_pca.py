# Run classical PCA and plot the first two principal components

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.classical import classical_pca
from qpca.data import DatasetName, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classical PCA on a dataset.")
    parser.add_argument(
        "--dataset", choices=("iris", "wine", "digits"), default="iris"
    )
    args = parser.parse_args()
    dataset: DatasetName = args.dataset

    features, labels, class_names = load_dataset(dataset)
    eigenvalues, eigenvectors = classical_pca(features)
    explained_ratio = eigenvalues / eigenvalues.sum()
    scores = (features - features.mean(axis=0)) @ eigenvectors[:, :2]

    print(f"Dataset: {dataset}")
    if dataset == "wine":
        print("Wine features are standardized to zero mean and unit variance.")
    elif dataset == "digits":
        print("Digits features are 8x8 pixel intensities, flattened to 64 features.")
    print(f"Observations: {features.shape[0]}")
    print(f"Features: {features.shape[1]}")
    print("Covariance eigenvalues (descending):")
    for index, (value, ratio) in enumerate(zip(eigenvalues, explained_ratio)):
        print(f"  PC{index + 1}: {value:.6f} ({ratio:.2%} of variance)")
    print(
        f"PC1 explains {explained_ratio[0] / explained_ratio[1]:.1f}x "
        "as much variance as PC2."
    )

    output_dir = Path(__file__).parent / "figures" / f"{dataset}_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "digits":
        scatter_figure, scatter_axis = plt.subplots(figsize=(7, 7))
        for label, name in enumerate(class_names):
            selected = labels == label
            scatter_axis.scatter(
                scores[selected, 0], scores[selected, 1], label=name, s=24
            )
        scatter_axis.set(
            title="Digits samples projected onto PC1 and PC2",
            xlabel=f"PC1 ({explained_ratio[0]:.2%} of variance)",
            ylabel=f"PC2 ({explained_ratio[1]:.2%} of variance)",
        )
        scatter_axis.set_box_aspect(1)
        scatter_axis.legend(title="Digit")
        scatter_axis.grid(alpha=0.2)
        scatter_figure.tight_layout()
        scatter_path = output_dir / "digits_classical_pca.png"
        scatter_figure.savefig(scatter_path, dpi=150)
        plt.close(scatter_figure)

        variance_figure, variance_axis = plt.subplots(figsize=(14, 7))
        colors = ["tab:blue", "tab:orange"] + ["lightgray"] * (
            len(eigenvalues) - 2
        )
        positions = np.arange(len(eigenvalues))
        variance_axis.bar(
            positions, explained_ratio * 100.0, color=colors
        )
        for index in range(2):
            variance_axis.annotate(
                f"PC{index + 1}: {explained_ratio[index]:.2%}",
                (positions[index], explained_ratio[index] * 100.0),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize="small",
            )
        tick_positions = sorted(
            set(range(0, len(eigenvalues), 4)) | {len(eigenvalues) - 1}
        )
        variance_axis.set_xticks(
            tick_positions,
            labels=[f"PC{index + 1}" for index in tick_positions],
            rotation=45,
            ha="right",
        )
        variance_axis.set(
            title=f"PC1 explains {explained_ratio[0] / explained_ratio[1]:.1f}x PC2",
            xlabel="Principal component",
            ylabel="Variance explained (%)",
            ylim=(0.0, explained_ratio[0] * 100.0 * 1.25),
        )
        variance_axis.grid(axis="y", alpha=0.2)
        variance_figure.tight_layout()
        variance_path = output_dir / "digits_explained_variance.png"
        variance_figure.savefig(variance_path, dpi=150)
        plt.close(variance_figure)
        print(f"Saved scatter plot to {scatter_path}")
        print(f"Saved explained-variance plot to {variance_path}")
    else:
        figure_height = max(5.0, len(eigenvalues) * 0.38)
        figure, (scatter_axis, variance_axis) = plt.subplots(
            1,
            2,
            figsize=(12, figure_height),
            gridspec_kw={"width_ratios": [1.35, 1]},
        )
        for label, name in enumerate(class_names):
            selected = labels == label
            scatter_axis.scatter(
                scores[selected, 0], scores[selected, 1], label=name, s=24
            )
        scatter_axis.set(
            title=f"{dataset.title()} samples projected onto PC1 and PC2",
            xlabel=f"PC1 ({explained_ratio[0]:.2%} of variance)",
            ylabel=f"PC2 ({explained_ratio[1]:.2%} of variance)",
        )
        scatter_axis.legend()
        scatter_axis.grid(alpha=0.2)

        component_labels = [
            f"PC{index + 1}" for index in range(len(eigenvalues))
        ]
        colors = ["tab:blue", "tab:orange"] + ["lightgray"] * (
            len(eigenvalues) - 2
        )
        positions = np.arange(len(eigenvalues))
        bars = variance_axis.barh(
            positions, explained_ratio * 100.0, color=colors
        )
        variance_axis.bar_label(
            bars, labels=[f"{ratio:.2%}" for ratio in explained_ratio], padding=3
        )
        variance_axis.set_yticks(positions, labels=component_labels)
        variance_axis.invert_yaxis()
        variance_axis.set(
            title=f"PC1 explains {explained_ratio[0] / explained_ratio[1]:.1f}x PC2",
            xlabel="Variance explained (%)",
            xlim=(0.0, explained_ratio[0] * 100.0 * 1.4),
        )
        variance_axis.grid(axis="x", alpha=0.2)
        figure.tight_layout()
        output_path = output_dir / f"{dataset}_classical_pca.png"
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
        print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
