import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpca.scalability import controlled_spectrum


class ScalabilityTests(unittest.TestCase):
    def test_controlled_spectrum_has_requested_dimension_trace_and_gap(self) -> None:
        spectrum = controlled_spectrum(8, 0.05)

        self.assertEqual(spectrum.size, 8)
        self.assertAlmostEqual(float(spectrum.sum()), 1.0)
        self.assertAlmostEqual(float(spectrum[0] - spectrum[1]), 0.05)
        self.assertTrue(np.all(spectrum[:-1] >= spectrum[1:]))

    def test_rejects_invalid_dimension_and_gap(self) -> None:
        for dimension in (True, 2, 3.5):
            with self.subTest(dimension=dimension):
                with self.assertRaises(ValueError):
                    controlled_spectrum(dimension, 0.05)
        for gap in (0.0, -0.1, 0.25, float("inf")):
            with self.subTest(gap=gap):
                with self.assertRaises(ValueError):
                    controlled_spectrum(8, gap)


if __name__ == "__main__":
    unittest.main()
