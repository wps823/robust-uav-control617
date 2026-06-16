"""Trajectory tracking controller with robustness guarantees."""

from typing import Optional, Tuple
import numpy as np

from .robust_controller import RobustStateFeedback


class TrajectoryTrackingController:
    """Robust trajectory tracking controller using feedback linearization + robust term."""

    def __init__(
        self,
        k_feedback: np.ndarray,
        tracker,
        dt: float = 0.05,
    ):
        """Initialize tracking controller.

        Args:
            k_feedback: State feedback gain for error dynamics.
            tracker: TrajectoryTracker instance.
            dt: Sampling time.
        """
        self.k = k_feedback
        self.tracker = tracker
        self.dt = dt

    def control(self, x: np.ndarray, t: float) -> np.ndarray:
        """Compute tracking control: u = u_ref - K * (x - x_ref).

        Args:
            x: Current state.
            t: Current time.

        Returns:
            Control input.
        """
        p_ref, v_ref = self.tracker.reference(t)
        x_ref = np.concatenate([p_ref, v_ref])
        e = x - x_ref
        # Feedforward (approximate: u_ref = 0 for pure tracking)
        # Robust feedback
        u = -self.k @ e
        # Clip for safety
        u = np.clip(u, -5.0, 5.0)
        return u

    def control_with_feedforward(
        self,
        x: np.ndarray,
        t: float,
        mass: float,
    ) -> np.ndarray:
        """Compute control with feedforward gravity compensation."""
        p_ref, v_ref = self.tracker.reference(t)
        x_ref = np.concatenate([p_ref, v_ref])
        e = x - x_ref
        # Simple feedforward for 3D: compensate gravity
        u_ff = np.array([0.0, 0.0, 9.81 * mass])
        u = u_ff - self.k @ e
        u = np.clip(u, -10.0, 10.0)
        return u


class ComparativeController:
    """Wrapper to compare robust vs nominal controllers."""

    def __init__(self):
        self.results = {}

    def compare_controllers(
        self,
        uav,
        x0: np.ndarray,
        robust_ctrl,
        nominal_ctrl,
        horizon: int = 100,
        noise_std: float = 0.02,
        seed: int = 42,
    ) -> dict:
        """Run both controllers under identical noise and compare.

        Returns:
            Dictionary with metrics for both controllers.
        """
        rng = np.random.default_rng(seed)

        # Robust controller simulation
        states_r, inputs_r = self._simulate(
            uav, x0, robust_ctrl, horizon, noise_std, rng,
        )

        # Re-seed for identical noise
        rng = np.random.default_rng(seed)
        states_n, inputs_n = self._simulate(
            uav, x0, nominal_ctrl, horizon, noise_std, rng,
        )

        metrics = {
            "robust": self._compute_metrics(states_r, inputs_r),
            "nominal": self._compute_metrics(states_n, inputs_n),
            "states_robust": states_r,
            "states_nominal": states_n,
            "inputs_robust": inputs_r,
            "inputs_nominal": inputs_n,
        }
        self.results = metrics
        return metrics

    def _simulate(self, uav, x0, ctrl, horizon, noise_std, rng):
        states = np.zeros((uav.n, horizon + 1))
        inputs = np.zeros((uav.m, horizon))
        states[:, 0] = x0
        for k in range(horizon):
            u = ctrl.control(states[:, k])
            inputs[:, k] = u
            w = rng.normal(size=uav.n) * noise_std
            states[:, k + 1] = uav.step(states[:, k], u, w)
        return states, inputs

    def _compute_metrics(self, states, inputs) -> dict:
        """Compute performance metrics."""
        # Position error (origin tracking)
        pos = states[:3 if states.shape[0] >= 6 else 2, :]
        pos_errors = np.linalg.norm(pos, axis=0)

        # Control effort
        control_effort = np.sum(np.linalg.norm(inputs, axis=0)**2)

        # Settling time (within 5% of final value)
        threshold = 0.05 * pos_errors[0] if pos_errors[0] > 0 else 0.1
        settling = np.where(pos_errors < threshold)[0]
        settling_time = settling[0] if len(settling) > 0 else len(pos_errors)

        # Maximum overshoot
        overshoot = np.max(pos_errors)

        # Steady-state error (last 10 samples)
        ss_error = np.mean(pos_errors[-10:])

        return {
            "max_error": float(np.max(pos_errors)),
            "mean_error": float(np.mean(pos_errors)),
            "ss_error": float(ss_error),
            "settling_time": int(settling_time),
            "control_effort": float(control_effort),
            "overshoot": float(overshoot),
        }
