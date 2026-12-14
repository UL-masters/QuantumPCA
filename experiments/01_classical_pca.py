# Run classical PCA on Iris and plots the first two principal components

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.classical import classical_pca
from qpca.data import load_iris_dataset


def main() -> None:
    features, labels, class_names = load_iris_dataset()
    eigenvalues, eigenvectors = classical_pca(features)
    explained_ratio = eigenvalues / eigenvalues.sum()
    scores = (features - features.mean(axis=0)) @ eigenvectors[:, :2]

    print(f"Iris observations: {features.shape[0]}")
    print(f"Features: {features.shape[1]}")
    print("Covariance eigenvalues (descending):")
    for index, (value, ratio) in enumerate(zip(eigenvalues, explained_ratio)):
        print(f"  PC{index + 1}: {value:.6f} ({ratio:.2%} of variance)")
    print(
        f"PC1 explains {explained_ratio[0] / explained_ratio[1]:.1f}x "
        "as much variance as PC2."
    )

    figure, (scatter_axis, variance_axis) = plt.subplots(
        1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    for label, name in enumerate(class_names):
        selected = labels == label
        scatter_axis.scatter(
            scores[selected, 0], scores[selected, 1], label=name, s=24
        )
    scatter_axis.set(
        title="Iris flowers projected onto PC1 and PC2",
        xlabel=f"PC1 ({explained_ratio[0]:.2%} of variance)",
        ylabel=f"PC2 ({explained_ratio[1]:.2%} of variance)",
    )
    scatter_axis.legend()
    scatter_axis.grid(alpha=0.2)

    component_labels = [f"PC{index + 1}" for index in range(len(eigenvalues))]
    colors = ["tab:blue", "tab:orange"] + ["lightgray"] * (len(eigenvalues) - 2)
    bars = variance_axis.bar(
        component_labels, explained_ratio * 100.0, color=colors
    )
    variance_axis.bar_label(
        bars, labels=[f"{ratio:.2%}" for ratio in explained_ratio], padding=3
    )
    variance_axis.set(
        title=f"PC1 explains {explained_ratio[0] / explained_ratio[1]:.1f}x PC2",
        ylabel="Variance explained (%)",
        ylim=(0.0, 100.0),
    )
    variance_axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "iris_classical_pca.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
