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


def data_with_covariance_spectrum(
    eigenvalues: NDArray[np.float64],
    observations: int,
    *,
    random_state: int,
) -> NDArray[np.float64]:
    """Create centered observations with the requested sample-covariance spectrum."""
    spectrum = np.asarray(eigenvalues, dtype=np.float64)
    if spectrum.ndim != 1 or spectrum.size < 1:
        raise ValueError("eigenvalues must be a non-empty 1D array")
    if not np.all(np.isfinite(spectrum)) or np.any(spectrum < 0.0):
        raise ValueError("eigenvalues must be finite and non-negative")
    if (
        isinstance(observations, bool)
        or not isinstance(observations, (int, np.integer))
        or observations <= spectrum.size
    ):
        raise ValueError("observations must be an integer greater than the dimension")
    if not np.isfinite(spectrum.sum()) or spectrum.sum() <= 0.0:
        raise ValueError("eigenvalues must have a finite positive sum")

    rng = np.random.default_rng(random_state)
    centered_basis = rng.normal(size=(observations, spectrum.size))
    centered_basis -= centered_basis.mean(axis=0)
    orthonormal_basis, _ = np.linalg.qr(centered_basis, mode="reduced")
    scales = np.sqrt((observations - 1) * spectrum)
    return orthonormal_basis * scales
