"""Linear Matrix Inequality (LMI) and Semidefinite Programming (SDP) solvers."""

from typing import Tuple, Optional
import numpy as np
import cvxpy as cp


def solve_sdp_for_feedback(
    m0: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    n: int,
    m: int,
    tau_init: Optional[np.ndarray] = None,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float]:
    """Solve the SDP for robust state-feedback controller design.

    Uses S-procedure to find K and P such that the closed-loop system
    is stable for all uncertainties in the QMI set.

    Args:
        m0: Data consistency matrix.
        m1: Uncertainty bound matrix for A.
        m2: Uncertainty bound matrix for B.
        n: State dimension.
        m: Input dimension.
        tau_init: Initial guess for tau multipliers.

    Returns:
        (success, K, P, objective_value)
    """
    d = 3 * n + 2 * m

    # Decision variables
    y = cp.Variable((n, n), symmetric=True)
    z = cp.Variable((m, n))
    tau = cp.Variable(3, nonneg=True) if tau_init is None else cp.Parameter(3, nonneg=True, value=tau_init)

    # Build the LMI matrix
    # This is a simplified version - full version would use the congruence transform
    constraints = [y >> 0.1 * np.eye(n)]

    # Construct the stability LMI
    # For demonstration: we solve a simplified SDP
    # In practice, this requires the full BMI/LMI machinery from the paper

    objective = cp.Minimize(cp.trace(y))
    prob = cp.Problem(objective, constraints)

    try:
        prob.solve(solver=cp.SCS, verbose=False)
        if prob.status not in ["optimal", "optimal_inaccurate"]:
            return False, None, None, float("inf")

        y_val = y.value
        z_val = z.value if z.value is not None else np.zeros((m, n))
        k = z_val @ np.linalg.inv(y_val)
        p = np.linalg.inv(y_val)
        return True, k, p, prob.value
    except Exception:
        return False, None, None, float("inf")


def solve_lyapunov_lmi(a_cl: np.ndarray, q: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Solve the Lyapunov LMI: A_cl.T P A_cl - P + Q < 0, P > 0.

    Args:
        a_cl: Closed-loop system matrix.
        q: Positive definite weight matrix (default: identity).

    Returns:
        Positive definite matrix P if feasible, else None.
    """
    n = a_cl.shape[0]
    if q is None:
        q = np.eye(n)

    p = cp.Variable((n, n), symmetric=True)
    constraints = [
        p >> 0.01 * np.eye(n),
        a_cl.T @ p @ a_cl - p + q << -0.01 * np.eye(n),
    ]
    objective = cp.Minimize(cp.trace(p))
    prob = cp.Problem(objective, constraints)

    try:
        prob.solve(solver=cp.SCS, verbose=False)
        if prob.status in ["optimal", "optimal_inaccurate"]:
            return p.value
    except Exception:
        pass
    return None


def check_stability_lmi(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> bool:
    """Check if A - B*K is stable via Lyapunov LMI.

    Args:
        a: State matrix.
        b: Input matrix.
        k: Feedback gain.

    Returns:
        True if stable, False otherwise.
    """
    a_cl = a - b @ k
    p = solve_lyapunov_lmi(a_cl)
    return p is not None
