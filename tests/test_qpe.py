import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.metrics import counting_qubits_for_precision, phase_resolution
from qpca.qpe import (
    qpe_eigenvalue_probabilities,
    qpe_mode_estimates,
    qpe_register_distribution,
)


class QpeTests(unittest.TestCase):
    def test_integer_phase_has_exact_register_outcome(self) -> None:
        probabilities = qpe_eigenvalue_probabilities([0.25], 3, 2.0 * np.pi)

        np.testing.assert_allclose(
            probabilities,
            [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            atol=1e-14,
        )

    def test_estimates_are_within_half_a_register_bin(self) -> None:
        eigenvalues = np.array([0.7, 0.2, 0.09, 0.01])
        time = 0.8 * 2.0 * np.pi / eigenvalues[0]

        estimates = qpe_mode_estimates(eigenvalues, 8, time)

        self.assertTrue(
            np.all(np.abs(estimates - eigenvalues) <= phase_resolution(time, 8) / 2.0)
        )

    def test_mixed_input_distribution_is_normalized_and_weighted(self) -> None:
        eigenvalues = np.array([0.75, 0.25])
        weights = np.array([0.25, 0.75])
        time = 2.0

        probabilities = qpe_register_distribution(eigenvalues, weights, 6, time)

        self.assertAlmostEqual(float(probabilities.sum()), 1.0)
        self.assertEqual(probabilities.shape, (64,))

    def test_rejects_phase_wrap_and_invalid_weights(self) -> None:
        with self.assertRaisesRegex(ValueError, "full turn"):
            qpe_eigenvalue_probabilities([1.0], 4, 2.0 * np.pi)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            qpe_register_distribution([0.5], [0.5], 4, 1.0)

    def test_precision_helper(self) -> None:
        qubits = counting_qubits_for_precision(2.0, 0.1)

        self.assertLessEqual(phase_resolution(2.0, qubits), 0.1)
        self.assertGreater(phase_resolution(2.0, qubits - 1), 0.1)


if __name__ == "__main__":
    unittest.main()