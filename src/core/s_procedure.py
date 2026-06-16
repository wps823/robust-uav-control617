"""S-procedure for robust stability analysis."""

from typing import Tuple, List
import numpy as np


def build_m_constraints(
    x_minus: np.ndarray,
    x_plus: np.ndarray,
    u_minus: np.ndarray,
    phi: np.ndarray,
    h_delta_a: float,
    h_delta_b: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build M-matrices for S-procedure constraints.

    M0: Data consistency constraint
    M1: A-uncertainty bound
    M2: B-uncertainty bound

    Args:
        x_minus: State data matrix (n x t).
        x_plus: Next state data matrix (n x t).
        u_minus: Input data matrix (m x t).
        phi: Phi matrix for noise.
        h_delta_a: Uncertainty bound for A.
        h_delta_b: Uncertainty bound for B.

    Returns:
        (M0, M1, M2)
    """
    n = x_minus.shape[0]
    m = u_minus.shape[0]
    d = 3 * n + 2 * m

    from .qmi import build_n0

    n0 = build_n0(x_minus, x_plus, u_minus, phi)

    # M0: data consistency
    c0 = np.hstack([np.eye(2 * n + m), np.zeros((2 * n + m, n + m))])
    m0 = c0.T @ n0 @ c0

    # M1: Delta_A bound
    ca = np.zeros((2 * n, d))
    ca[:n, :n] = np.eye(n)
    ca[n:, 2 * n + m : 3 * n + m] = np.eye(n)
    ma_core = np.block(
        [
            [(h_delta_a**2) * np.eye(n), np.zeros((n, n))],
            [np.zeros((n, n)), -np.eye(n)],
        ]
    )
    m1 = ca.T @ ma_core @ ca

    # M2: Delta_B bound
    cb = np.zeros((n + m, d))
    cb[:n, :n] = np.eye(n)
    cb[n:, 3 * n + m :] = np.eye(m)
    mb_core = np.block(
        [
            [(h_delta_b**2) * np.eye(n), np.zeros((n, m))],
            [np.zeros((m, n)), -np.eye(m)],
        ]
    )
    m2 = cb.T @ mb_core @ cb

    return m0, m1, m2


def find_sprocedure_tau(
    ns: np.ndarray,
    mats: List[np.ndarray],
    grid_points: int = 50,
) -> Tuple[bool, Tuple[float, ...], float]:
    """Grid search for S-procedure multipliers tau.

    Find tau_i >= 0 such that Ns + sum(tau_i * M_i) < 0.

    Args:
        ns: Stability matrix.
        mats: List of constraint matrices [M0, M1, M2, ...].
        grid_points: Number of grid points per dimension.

    Returns:
        (found, tau_tuple, best_max_eig)
    """
    values = np.r_[0.0, np.logspace(-6, 6, grid_points)]
    best_val = float("inf")
    best_tau = tuple(0.0 for _ in mats)

    # For 3 matrices, this is a 3D grid search
    if len(mats) == 3:
        for t0 in values:
            for t1 in values:
                for t2 in values:
                    lmi = ns + t0 * mats[0] + t1 * mats[1] + t2 * mats[2]
                    val = float(np.max(np.linalg.eigvalsh(0.5 * (lmi + lmi.T))))
                    if val < best_val:
                        best_val = val
                        best_tau = (float(t0), float(t1), float(t2))
    elif len(mats) == 2:
        for t0 in values:
            for t1 in values:
                lmi = ns + t0 * mats[0] + t1 * mats[1]
                val = float(np.max(np.linalg.eigvalsh(0.5 * (lmi + lmi.T))))
                if val < best_val:
                    best_val = val
                    best_tau = (float(t0), float(t1))
    elif len(mats) == 1:
        for t0 in values:
            lmi = ns + t0 * mats[0]
            val = float(np.max(np.linalg.eigvalsh(0.5 * (lmi + lmi.T))))
            if val < best_val:
                best_val = val
                best_tau = (float(t0),)

    return best_val < -1e-6, best_tau, best_val


def lifting(
    a0: np.ndarray,
    b0: np.ndarray,
    da: np.ndarray,
    db: np.ndarray,
) -> np.ndarray:
    """Build the lifting matrix Psi = [I; A0.T; B0.T; Delta_A.T; Delta_B.T].

    Args:
        a0: Nominal A matrix.
        b0: Nominal B matrix.
        da: A uncertainty.
        db: B uncertainty.

    Returns:
        The lifting matrix.
    """
    n = a0.shape[0]
    return np.vstack([np.eye(n), a0.T, b0.T, da.T, db.T])


def selection_matrices(n: int, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build selection matrices H_A and H_B.

    Args:
        n: State dimension.
        m: Input dimension.

    Returns:
        (H_A, H_B)
    """
    d = 3 * n + 2 * m
    h_a = np.hstack(
        [
            np.zeros((n, n)),
            np.eye(n),
            np.zeros((n, m)),
            np.eye(n),
            np.zeros((n, m)),
        ]
    )
    h_b = np.hstack(
        [
            np.zeros((m, n)),
            np.zeros((m, n)),
            np.eye(m),
            np.zeros((m, n)),
            np.eye(m),
        ]
    )
    assert h_a.shape == (n, d)
    assert h_b.shape == (m, d)
    return h_a, h_b
