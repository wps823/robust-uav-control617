"""Adaptive control with online parameter estimation."""

from typing import Optional
import numpy as np


class AdaptiveController:
    """Recursive Least Squares (RLS) adaptive controller.

    Online estimation of system parameters with forgetting factor.
    """

    def __init__(
        self,
        n: int,
        m: int,
        forgetting_factor: float = 0.98,
        initial_covariance: float = 100.0,
        k_design_method: str = "pole_placement",
    ):
        """Initialize adaptive controller.

        Args:
            n: State dimension.
            m: Input dimension.
            forgetting_factor: RLS forgetting factor (0 < lambda <= 1).
            initial_covariance: Initial covariance diagonal value.
            k_design_method: Method to design K from estimated parameters.
        """
        self.n = n
        self.m = m
        self.lambda_ = forgetting_factor
        self.k_method = k_design_method

        # Parameter estimate: theta = [A.flatten(), B.flatten()]
        self.theta = np.zeros(n * (n + m))
        self.P = np.eye(n * (n + m)) * initial_covariance

        self.A_est = np.zeros((n, n))
        self.B_est = np.zeros((n, m))
        self.k = np.zeros((m, n))

        self.step_count = 0
        self.update_interval = 5  # Update K every N steps

    def update(self, x: np.ndarray, u: np.ndarray, x_next: np.ndarray):
        """Update parameter estimates using RLS.

        Args:
            x: Current state.
            u: Applied input.
            x_next: Next state.
        """
        # Regressor: phi = [x; u]
        phi = np.concatenate([x, u])  # (n+m,)

        for i in range(self.n):
            # Update each row of [A, B]
            y_i = x_next[i]
            theta_i = self.theta[i * (self.n + self.m):(i + 1) * (self.n + self.m)]

            # RLS update
            P_i = self.P[i * (self.n + self.m):(i + 1) * (self.n + self.m),
                         i * (self.n + self.m):(i + 1) * (self.n + self.m)]

            k_gain = P_i @ phi / (self.lambda_ + phi.T @ P_i @ phi)
            theta_i_new = theta_i + k_gain * (y_i - phi.T @ theta_i)
            P_i_new = (P_i - np.outer(k_gain, phi.T @ P_i)) / self.lambda_

            self.theta[i * (self.n + self.m):(i + 1) * (self.n + self.m)] = theta_i_new
            self.P[i * (self.n + self.m):(i + 1) * (self.n + self.m),
                   i * (self.n + self.m):(i + 1) * (self.n + self.m)] = P_i_new

        # Extract A and B
        self.A_est = self.theta[:self.n * self.n].reshape((self.n, self.n))
        self.B_est = self.theta[self.n * self.n:].reshape((self.n, self.m))

        self.step_count += 1

        # Update controller periodically
        if self.step_count % self.update_interval == 0:
            self._update_controller()

    def _update_controller(self):
        """Design controller from estimated parameters."""
        try:
            from scipy.linalg import solve_discrete_are
            Q = np.eye(self.n)
            R = np.eye(self.m) * 0.1
            P = solve_discrete_are(self.A_est, self.B_est, Q, R)
            self.k = np.linalg.inv(R + self.B_est.T @ P @ self.B_est) @ self.B_est.T @ P @ self.A_est
        except Exception:
            # Fallback: keep previous K or use simple proportional
            if np.allclose(self.k, 0):
                self.k = np.eye(self.m, self.n) * 0.5

    def control(self, x: np.ndarray) -> np.ndarray:
        """Compute control input."""
        return -self.k @ x

    def get_estimates(self) -> tuple:
        """Return current parameter estimates."""
        return self.A_est.copy(), self.B_est.copy(), self.k.copy()


class GainScheduledController:
    """Gain-scheduled controller for varying operating points."""

    def __init__(self, operating_points: list, gains: list):
        """Initialize gain-scheduled controller.

        Args:
            operating_points: List of operating point states.
            gains: List of corresponding feedback gains.
        """
        self.operating_points = np.array(operating_points)
        self.gains = gains

    def control(self, x: np.ndarray) -> np.ndarray:
        """Interpolate gain based on current state."""
        # Find nearest operating point
        distances = np.linalg.norm(self.operating_points - x, axis=1)
        nearest_idx = np.argmin(distances)

        # Simple nearest-neighbor (could be weighted interpolation)
        return -self.gains[nearest_idx] @ x
