"""Lyapunov stability analysis for discrete-time systems."""

from typing import Tuple, Optional, List
import numpy as np


def solve_discrete_lyapunov(a: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Solve the discrete-time Lyapunov equation: A.T P A - P + Q = 0.

    Uses the vectorization approach: vec(P) = (I - kron(A.T, A.T))^{-1} vec(Q).

    Args:
        a: State transition matrix.
        q: Positive semidefinite weight matrix.

    Returns:
        Symmetric solution matrix P.
    """
    n = a.shape[0]
    mat = np.eye(n * n) - np.kron(a.T, a.T)
    vec = np.linalg.solve(mat, q.reshape(-1, order="F"))
    p = vec.reshape((n, n), order="F")
    return 0.5 * (p + p.T)


def check_stability(a: np.ndarray) -> bool:
    """Check stability by spectral radius.

    Args:
        a: State matrix.

    Returns:
        True if spectral radius < 1.
    """
    return spectral_radius(a) < 1.0 - 1e-8


def spectral_radius(a: np.ndarray) -> float:
    """Compute the spectral radius of a matrix.

    Args:
        a: Square matrix.

    Returns:
        max(|eigenvalues|)
    """
    return float(np.max(np.abs(np.linalg.eigvals(a))))


def compute_iss_parameters(
    a0: np.ndarray,
    b0: np.ndarray,
    k: np.ndarray,
    delta_a: float,
    delta_b: float,
    n_samples: int = 500,
    seed: int = 42,
) -> Tuple[float, float, float, float, float, float]:
    """Compute ISS (Input-to-State Stability) parameters via sampling.

    For the uncertain system x+ = (A - B K) x + w with
    A in B(A0, delta_A), B in B(B0, delta_B).

    Returns:
        (alpha, beta, rho, gamma, lambda_max, lambda_min)
    """
    rng = np.random.default_rng(seed)
    n, m = b0.shape[0], b0.shape[1]

    # Nominal closed-loop
    a_cl0 = a0 - b0 @ k
    y = solve_discrete_lyapunov(a_cl0, np.eye(n))

    # Sample uncertainties
    samples = []
    for _ in range(n_samples):
        da = _norm_scaled(rng, (n, n), delta_a)
        db = _norm_scaled(rng, (n, m), delta_b)
        samples.append((a0 + da, b0 + db))

    alpha = min(
        min_eig(y - (a - b @ k).T @ y @ (a - b @ k))
        for a, b in samples
    )
    beta = max(
        np.linalg.norm(y @ (a - b @ k), 2)
        for a, b in samples
    )
    lam_max = float(np.linalg.eigvalsh(y).max())
    lam_min = float(np.linalg.eigvalsh(y).min())

    if alpha <= 0:
        return alpha, beta, 0.0, float("inf"), lam_max, lam_min

    rho = alpha / (2.0 * lam_max)
    c = 2.0 * beta**2 / alpha + lam_max
    gamma = float(np.sqrt(c / (rho * lam_min)))

    return alpha, beta, rho, gamma, lam_max, lam_min


def simulate_iss_trajectory(
    a0: np.ndarray,
    b0: np.ndarray,
    k: np.ndarray,
    delta_a: float,
    delta_b: float,
    x0: np.ndarray,
    w_sup: float,
    horizon: int,
    rho: float,
    gamma: float,
    lam_max: float,
    lam_min: float,
    seed: int = 42,
) -> Tuple[List[float], List[float]]:
    """Simulate a trajectory and compute ISS bounds.

    Returns:
        (state_norms, iss_bounds)
    """
    rng = np.random.default_rng(seed)
    n, m = b0.shape[0], b0.shape[1]

    # Generate sample models
    samples = []
    for _ in range(400):
        da = _norm_scaled(rng, (n, n), delta_a)
        db = _norm_scaled(rng, (n, m), delta_b)
        samples.append((a0 + da, b0 + db))

    x = x0.copy()
    norms = [float(np.linalg.norm(x))]
    bounds = [
        float(np.sqrt(lam_max / lam_min) * np.linalg.norm(x0) + gamma * w_sup)
    ]

    for t in range(1, horizon + 1):
        a, b = samples[rng.integers(0, len(samples))]
        w = _norm_scaled(rng, (n, 1), w_sup).ravel()
        x = (a - b @ k) @ x + w
        bound = np.sqrt(lam_max / lam_min) * ((1.0 - rho) ** (t / 2.0)) * np.linalg.norm(x0) + gamma * w_sup
        norms.append(float(np.linalg.norm(x)))
        bounds.append(float(bound))

    return norms, bounds


def min_eig(a: np.ndarray) -> float:
    """Minimum eigenvalue of a symmetric matrix."""
    return float(np.min(np.linalg.eigvalsh(0.5 * (a + a.T))))


def max_eig(a: np.ndarray) -> float:
    """Maximum eigenvalue of a symmetric matrix."""
    return float(np.max(np.linalg.eigvalsh(0.5 * (a + a.T))))


def _norm_scaled(
    rng: np.random.Generator,
    shape: Tuple[int, int],
    radius: float,
) -> np.ndarray:
    """Generate random matrix with bounded spectral norm."""
    raw = rng.normal(size=shape)
    return raw / max(np.linalg.norm(raw, 2), 1e-12) * rng.uniform(0.0, radius)
