import numpy as np
from numpy.typing import NDArray


def controlled_spectrum(dimension: int, eigengap: float) -> NDArray[np.float64]:
    """Create a trace-one spectrum with a specified gap between its top pair."""
    if (
        isinstance(dimension, bool)
        or not isinstance(dimension, (int, np.integer))
        or dimension < 3
    ):
        raise ValueError("dimension must be an integer of at least 3")
    if not np.isfinite(eigengap) or eigengap <= 0.0 or eigengap >= 0.25:
        raise ValueError("eigengap must be finite and between 0 and 0.25")

    tail_value = eigengap / (dimension - 2)
    return np.concatenate(
        (
            np.array([0.5, 0.5 - eigengap], dtype=np.float64),
            np.full(dimension - 2, tail_value, dtype=np.float64),
        )
    )
