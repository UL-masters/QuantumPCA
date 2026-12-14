import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.data import covariance_density_matrix
from qpca.density_matrix_exp import (
    density_matrix_exponentiation,
    exact_density_matrix_evolution,
    partial_swap_step,
    trace_distance,
)


class DensityMatrixExponentiationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rho = np.array([[0.7, 0.0], [0.0, 0.3]], dtype=complex)
        self.sigma = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)

    def test_partial_swap_matches_explicit_swap_unitary(self) -> None:
        delta_t = 0.17
        swap = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=complex,
        )
        identity = np.eye(4, dtype=complex)
        unitary = np.cos(delta_t) * identity - 1j * np.sin(delta_t) * swap
        joint = np.kron(self.rho, self.sigma)
        evolved = unitary @ joint @ unitary.conj().T
        expected = np.trace(evolved.reshape(2, 2, 2, 2), axis1=0, axis2=2)

        actual = partial_swap_step(self.rho, self.sigma, delta_t)

        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertAlmostEqual(float(np.trace(actual).real), 1.0)
        self.assertTrue(np.allclose(actual, actual.conj().T))

    def test_more_copies_reduce_error_against_ideal_evolution(self) -> None:
        t = 0.8
        ideal = exact_density_matrix_evolution(self.rho, self.sigma, t)
        errors = [
            trace_distance(
                density_matrix_exponentiation(self.rho, self.sigma, t, n_steps),
                ideal,
            )
            for n_steps in (20, 40, 80)
        ]

        self.assertTrue(1.8 < errors[0] / errors[1] < 2.2)
        self.assertTrue(1.8 < errors[1] / errors[2] < 2.2)

    def test_error_is_quadratic_in_time_for_small_steps(self) -> None:
        errors = []
        for t in (0.4, 0.8):
            approximate = density_matrix_exponentiation(self.rho, self.sigma, t, 40)
            ideal = exact_density_matrix_evolution(self.rho, self.sigma, t)
            errors.append(trace_distance(approximate, ideal))

        self.assertTrue(3.5 < errors[1] / errors[0] < 4.5)

    def test_zero_time_is_identity_for_any_step_count(self) -> None:
        actual = density_matrix_exponentiation(self.rho, self.sigma, 0.0, 7)
        np.testing.assert_allclose(actual, self.sigma, atol=1e-12)

    def test_rejects_invalid_step_count_and_non_density_rho(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive integer"):
            density_matrix_exponentiation(self.rho, self.sigma, 1.0, 0)
        with self.assertRaisesRegex(ValueError, "trace one"):
            partial_swap_step(np.eye(2), self.sigma, 0.1)


class CovarianceDensityMatrixTests(unittest.TestCase):
    def test_returns_trace_one_centered_covariance(self) -> None:
        data = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 8.0]])
        density_matrix = covariance_density_matrix(data)
        centered = data - data.mean(axis=0)
        expected = centered.T @ centered
        expected /= np.trace(expected)

        np.testing.assert_allclose(density_matrix, expected)
        self.assertAlmostEqual(float(np.trace(density_matrix)), 1.0)
        self.assertGreaterEqual(np.linalg.eigvalsh(density_matrix)[0], -1e-12)

    def test_rejects_constant_or_invalid_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "nonzero total variance"):
            covariance_density_matrix(np.ones((3, 2)))
        with self.assertRaisesRegex(ValueError, "at least two observations"):
            covariance_density_matrix(np.ones((1, 2)))


if __name__ == "__main__":
    unittest.main()