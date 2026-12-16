import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.classical import (
    classical_pca,
    covariance_matrix,
    iterative_topk_pca,
    randomized_pca,
)
from qpca.data import (
    density_matrix_eigenvalues,
    load_dataset,
    load_iris_dataset,
)


class ClassicalPcaTests(unittest.TestCase):
    def test_pca_sorts_eigenpairs_and_returns_orthonormal_vectors(self) -> None:
        data = np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 0.0], [0.0, -2.0]])

        eigenvalues, eigenvectors = classical_pca(data)

        np.testing.assert_allclose(eigenvalues, [8.0 / 3.0, 2.0 / 3.0])
        np.testing.assert_allclose(eigenvectors.T @ eigenvectors, np.eye(2))
        np.testing.assert_allclose(
            covariance_matrix(data) @ eigenvectors,
            eigenvectors * eigenvalues,
        )

    def test_randomized_pca_recovers_top_components(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(size=(500, 4)) * np.array([5.0, 3.0, 1.0, 0.1])

        exact_values, exact_vectors = classical_pca(data)
        approximate_values, approximate_vectors = randomized_pca(
            data, 2, random_state=42
        )

        np.testing.assert_allclose(approximate_values, exact_values[:2], rtol=1e-10)
        np.testing.assert_allclose(
            approximate_vectors.T @ approximate_vectors, np.eye(2), atol=1e-12
        )
        subspace_cosines = np.linalg.svd(
            exact_vectors[:, :2].T @ approximate_vectors,
            compute_uv=False,
        )
        self.assertAlmostEqual(
            float(np.mean(subspace_cosines**2)),
            1.0,
            places=10,
        )

    def test_randomized_pca_rejects_invalid_component_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "n_components"):
            randomized_pca(np.ones((5, 3)), 4)

    def test_iterative_topk_pca_matches_exact_top_eigenpairs(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(size=(500, 5)) * np.array([5.0, 3.0, 1.0, 0.1, 0.01])

        exact_values, exact_vectors = classical_pca(data)
        values, vectors = iterative_topk_pca(data, 2)

        np.testing.assert_allclose(values, exact_values[:2], rtol=1e-10)
        np.testing.assert_allclose(
            np.abs(exact_vectors[:, :2].T @ vectors), np.eye(2), atol=1e-9
        )

    def test_iterative_topk_pca_requires_fewer_components_than_features(self) -> None:
        with self.assertRaisesRegex(ValueError, "smaller than"):
            iterative_topk_pca(np.ones((5, 3)), 3)

    def test_iris_dataset_has_expected_shape_and_valid_covariance(self) -> None:
        features, labels, names = load_iris_dataset()
        covariance = covariance_matrix(features)

        self.assertEqual(features.shape, (150, 4))
        self.assertEqual(labels.shape, (150,))
        self.assertEqual(len(names), 3)
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) >= 0.0))

    def test_wine_dataset_is_standardized_and_has_thirteen_features(self) -> None:
        features, labels, names = load_dataset("wine")

        self.assertEqual(features.shape, (178, 13))
        self.assertEqual(labels.shape, (178,))
        self.assertEqual(len(names), 3)
        np.testing.assert_allclose(features.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(features.std(axis=0), 1.0, atol=1e-12)

    def test_digits_dataset_has_64_features_and_ten_classes(self) -> None:
        features, labels, names = load_dataset("digits")

        self.assertEqual(features.shape, (1797, 64))
        self.assertEqual(labels.shape, (1797,))
        self.assertEqual(len(names), 10)
        self.assertEqual(float(features.min()), 0.0)
        self.assertEqual(float(features.max()), 16.0)

    def test_density_spectrum_clips_only_numerical_negative_eigenvalues(self) -> None:
        spectrum = density_matrix_eigenvalues(
            np.diag([1.0 + 5e-13, -5e-13])
        )

        np.testing.assert_allclose(spectrum, [1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            density_matrix_eigenvalues(np.diag([1.01, -0.01]))
        with self.assertRaisesRegex(ValueError, "square matrix"):
            density_matrix_eigenvalues(np.ones((2, 3)))

    def test_rejects_non_finite_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            classical_pca(np.array([[0.0], [np.inf]]))


if __name__ == "__main__":
    unittest.main()
