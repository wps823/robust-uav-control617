"""Quadratic Matrix Inequality (QMI) utilities for data-driven robust control."""

from typing import Tuple
import numpy as np

TOL = 1e-8


def build_phi(n: int, t: int, eps: float) -> np.ndarray:
    """Build the Phi matrix for noise characterization.

    Phi = [eps^2 * I_n, 0; 0, -I_t]

    Args:
        n: State dimension.
        t: Number of time steps (data window size).
        eps: Noise bound parameter.

    Returns:
        The (n+t) x (n+t) Phi matrix.
    """
    return np.block(
        [
            [eps**2 * np.eye(n), np.zeros((n, t))],
            [np.zeros((t, n)), -np.eye(t)],
        ]
    )


def build_n0(
    x_minus: np.ndarray,
    x_plus: np.ndarray,
    u_minus: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    """Build the N0 matrix from data matrices.

    N0 = F @ Phi @ F.T where F = [I, X+; 0, -X-; 0, -U-]

    Args:
        x_minus: State matrix (n x t).
        x_plus: Next state matrix (n x t).
        u_minus: Input matrix (m x t).
        phi: Phi matrix from build_phi.

    Returns:
        The N0 matrix.
    """
    n, t = x_minus.shape
    m = u_minus.shape[0]
    f = np.vstack(
        [
            np.hstack([np.eye(n), x_plus]),
            np.hstack([np.zeros((n, n)), -x_minus]),
            np.hstack([np.zeros((m, n)), -u_minus]),
        ]
    )
    return f @ phi @ f.T


def q0_from_n0(n0: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Extract Q0 from N0 given system matrices (A, B).

    Q0 = X0.T @ N0 @ X0 where X0 = [I; A.T; B.T]

    Args:
        n0: N0 matrix.
        a: State transition matrix.
        b: Input matrix.

    Returns:
        The Q0 matrix.
    """
    x0 = np.vstack([np.eye(a.shape[0]), a.T, b.T])
    return x0.T @ n0 @ x0


def make_data(
    seed: int = 1,
    eps: float = 0.05,
    n: int = 2,
    m: int = 1,
    t: int = 5,
) -> Tuple[np.ndarray, ...]:
    """Generate synthetic data for a linear system with bounded noise.

    x_{k+1} = A x_k + B u_k + w_k,  ||w_k|| <= eps

    Args:
        seed: Random seed.
        eps: Noise bound.
        n: State dimension.
        m: Input dimension.
        t: Number of time steps.

    Returns:
        Tuple (A, B, X_minus, X_plus, U_minus, W).
    """
    rng = np.random.default_rng(seed)

    # Default 2D system (can be overridden)
    if n == 2 and m == 1:
        a = np.array([[0.58, 0.10], [-0.04, 0.66]])
        b = np.array([[0.20], [0.12]])
    else:
        a = rng.normal(size=(n, n)) * 0.3
        b = rng.normal(size=(n, m)) * 0.3

    x_minus = rng.normal(size=(n, t))
    u_minus = rng.normal(size=(m, t))

    # Bounded noise
    w = np.column_stack(
        [
            _norm_scaled(rng, (n, 1), 0.5 * eps).ravel()
            for _ in range(t)
        ]
    )
    x_plus = a @ x_minus + b @ u_minus + w
    return a, b, x_minus, x_plus, u_minus, w


def _norm_scaled(
    rng: np.random.Generator,
    shape: Tuple[int, int],
    radius: float,
) -> np.ndarray:
    """Generate a random vector with scaled norm."""
    raw = rng.normal(size=shape)
    return raw / max(np.linalg.norm(raw, 2), 1e-12) * rng.uniform(0.0, radius)
