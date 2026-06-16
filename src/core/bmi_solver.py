"""BMI (Bilinear Matrix Inequality) solver using V-K iteration.

Implements the iterative algorithm for solving BMI feasibility problems
arising in robust controller design with data-driven uncertainty sets.
"""

from typing import Tuple, Optional, List
import numpy as np
import cvxpy as cp


class VKIterator:
    """V-K iteration for BMI feasibility: find P > 0, K such that
    (A - B K).T P (A - B K) - P < 0 for all (A,B) in uncertainty set.
    """

    def __init__(
        self,
        a0: np.ndarray,
        b0: np.ndarray,
        delta_a: float,
        delta_b: float,
        max_iter: int = 30,
        tol: float = 1e-4,
    ):
        self.a0 = a0
        self.b0 = b0
        self.delta_a = delta_a
        self.delta_b = delta_b
        self.max_iter = max_iter
        self.tol = tol
        self.history = []

    def solve(
        self,
        n_samples: int = 50,
        seed: int = 42,
    ) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """Run V-K iteration to find robust (P, K).

        Args:
            n_samples: Number of uncertainty samples per iteration.
            seed: Random seed.

        Returns:
            (success, K, P)
        """
        rng = np.random.default_rng(seed)
        n, m = self.b0.shape[0], self.b0.shape[1]

        # Initial K from nominal LQR
        try:
            from scipy.linalg import solve_discrete_are
            q = np.eye(n)
            r = np.eye(m) * 0.1
            p_init = solve_discrete_are(self.a0, self.b0, q, r)
            k_init = np.linalg.inv(r + self.b0.T @ p_init @ self.b0) @ self.b0.T @ p_init @ self.a0
        except Exception:
            k_init = np.zeros((m, n))
            p_init = np.eye(n)

        k_current = np.atleast_2d(k_init)
        p_current = p_init

        for iteration in range(self.max_iter):
            # Sample uncertainties
            samples = []
            for _ in range(n_samples):
                da = self._norm_scaled(rng, (n, n), self.delta_a)
                db = self._norm_scaled(rng, (n, m), self.delta_b)
                samples.append((self.a0 + da, self.b0 + db))

            # Step 1: Fix K, solve for P (convex LMI)
            p_var = cp.Variable((n, n), symmetric=True)
            constraints = [p_var >> 0.01 * np.eye(n)]

            for a, b in samples:
                a_cl = a - b @ k_current
                constraints.append(
                    a_cl.T @ p_var @ a_cl - p_var << -0.001 * np.eye(n)
                )

            prob = cp.Problem(cp.Minimize(cp.trace(p_var)), constraints)
            try:
                prob.solve(solver=cp.SCS, verbose=False)
                if prob.status not in ["optimal", "optimal_inaccurate"]:
                    # K iteration failed, try fixing P and updating K
                    pass
                else:
                    p_current = p_var.value
            except Exception:
                pass

            # Step 2: Fix P, solve for K (convex LMI if P is fixed)
            k_var = cp.Variable((m, n))
            constraints_k = []

            for a, b in samples:
                a_cl_expr = a - b @ k_var
                constraints_k.append(
                    a_cl_expr.T @ p_current @ a_cl_expr - p_current << -0.001 * np.eye(n)
                )

            prob_k = cp.Problem(cp.Minimize(cp.trace(k_var @ k_var.T)), constraints_k)
            try:
                prob_k.solve(solver=cp.SCS, verbose=False)
                if prob_k.status in ["optimal", "optimal_inaccurate"]:
                    k_new = k_var.value
                    diff = np.linalg.norm(k_new - k_current, "fro")
                    self.history.append({
                        "iter": iteration,
                        "k_diff": diff,
                        "status": prob_k.status,
                    })
                    k_current = np.atleast_2d(k_new)

                    if diff < self.tol:
                        return True, k_current, p_current
                else:
                    self.history.append({
                        "iter": iteration,
                        "k_diff": float("inf"),
                        "status": prob_k.status,
                    })
            except Exception as e:
                self.history.append({
                    "iter": iteration,
                    "k_diff": float("inf"),
                    "status": f"error: {e}",
                })

        # Final validation
        is_valid = self._validate(k_current, samples)
        return is_valid, k_current, p_current

    def _validate(self, k: np.ndarray, samples: List[Tuple[np.ndarray, np.ndarray]]) -> bool:
        """Validate K against all samples."""
        for a, b in samples:
            a_cl = a - b @ k
            eigs = np.abs(np.linalg.eigvals(a_cl))
            if np.max(eigs) >= 1.0 - 1e-6:
                return False
        return True

    def _norm_scaled(
        self,
        rng: np.random.Generator,
        shape: Tuple[int, int],
        radius: float,
    ) -> np.ndarray:
        raw = rng.normal(size=shape)
        return raw / max(np.linalg.norm(raw, 2), 1e-12) * rng.uniform(0.0, radius)


def grid_search_robust_k(
    a0: np.ndarray,
    b0: np.ndarray,
    delta_a: float,
    delta_b: float,
    k_range: Tuple[float, float] = (-5.0, 5.0),
    n_grid: int = 20,
    n_samples: int = 100,
    seed: int = 42,
) -> Tuple[Optional[np.ndarray], float]:
    """Grid search for robustly stabilizing K (for 1D/2D systems).

    Returns:
        (best_K, best_worst_rho)
    """
    rng = np.random.default_rng(seed)
    n, m = b0.shape[0], b0.shape[1]

    if n > 2 or m > 2:
        return None, float("inf")

    samples = []
    for _ in range(n_samples):
        da = rng.normal(size=(n, n)) * delta_a / np.sqrt(n)
        db = rng.normal(size=(n, m)) * delta_b / np.sqrt(m)
        samples.append((a0 + da, b0 + db))

    best_k = None
    best_rho = float("inf")

    if m == 1 and n == 2:
        # 2D grid for K = [k1, k2]
        grid = np.linspace(k_range[0], k_range[1], n_grid)
        for k1 in grid:
            for k2 in grid:
                k = np.array([[k1, k2]])
                worst = max(
                    np.max(np.abs(np.linalg.eigvals(a - b @ k)))
                    for a, b in samples
                )
                if worst < best_rho:
                    best_rho = worst
                    best_k = k.copy()
    elif m == 2 and n == 4:
        # Simplified: diagonal K structure
        grid = np.linspace(0.5, 5.0, n_grid)
        for kp in grid:
            for kv in grid:
                k = np.array([
                    [kp, 0, kv, 0],
                    [0, kp, 0, kv],
                ])
                worst = max(
                    np.max(np.abs(np.linalg.eigvals(a - b @ k)))
                    for a, b in samples
                )
                if worst < best_rho:
                    best_rho = worst
                    best_k = k.copy()

    return best_k, best_rho
