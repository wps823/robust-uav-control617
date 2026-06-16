"""Frequency domain analysis for robust control systems."""

from typing import Tuple
import numpy as np


def compute_singular_values(a: np.ndarray, b: np.ndarray, k: np.ndarray,
                            omega_range: np.ndarray) -> np.ndarray:
    """Compute singular values of the sensitivity function over frequency.

    S(z) = (I - z^{-1} A_cl)^{-1}

    Args:
        a: State matrix.
        b: Input matrix.
        k: Feedback gain.
        omega_range: Array of frequencies [rad/s].

    Returns:
        Array of max singular values for each frequency.
    """
    a_cl = a - b @ k
    n = a_cl.shape[0]
    svs = []

    for omega in omega_range:
        z = np.exp(1j * omega)
        try:
            s = np.linalg.inv(np.eye(n) - z**(-1) * a_cl)
            sv = np.linalg.norm(s, 2)
            svs.append(sv)
        except np.linalg.LinAlgError:
            svs.append(np.inf)

    return np.array(svs)


def compute_complementary_sensitivity(a: np.ndarray, b: np.ndarray, k: np.ndarray,
                                      omega_range: np.ndarray) -> np.ndarray:
    """Compute complementary sensitivity T(z) = A_cl (I - z^{-1} A_cl)^{-1}.

    Args:
        a: State matrix.
        b: Input matrix.
        k: Feedback gain.
        omega_range: Array of frequencies [rad/s].

    Returns:
        Array of max singular values for each frequency.
    """
    a_cl = a - b @ k
    n = a_cl.shape[0]
    svs = []

    for omega in omega_range:
        z = np.exp(1j * omega)
        try:
            s = np.linalg.inv(np.eye(n) - z**(-1) * a_cl)
            t = a_cl @ s
            sv = np.linalg.norm(t, 2)
            svs.append(sv)
        except np.linalg.LinAlgError:
            svs.append(np.inf)

    return np.array(svs)


def compute_robustness_margin(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> Tuple[float, float]:
    """Compute gain and phase margins using sensitivity analysis.

    Returns:
        (gain_margin_db, phase_margin_deg)
    """
    omega_range = np.linspace(0.01, np.pi, 500)
    svs = compute_singular_values(a, b, k, omega_range)

    max_sv = np.max(svs)
    if max_sv > 0 and not np.isinf(max_sv):
        gain_margin = 1.0 / max_sv
        gain_margin_db = 20 * np.log10(gain_margin)
        # Approximate phase margin from peak sensitivity
        phase_margin = 2 * np.arcsin(1.0 / (2 * max_sv)) * 180.0 / np.pi
        return gain_margin_db, phase_margin

    return 0.0, 0.0
