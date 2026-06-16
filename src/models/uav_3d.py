"""3D UAV (quadrotor) model with position and attitude states."""

from typing import Tuple
import numpy as np


class UAV3D:
    """Simplified 3D quadrotor model for robust control.

    State: x = [px, py, pz, vx, vy, vz].T
    Input: u = [ax, ay, az].T (acceleration in body frame, approx)

    This is a simplified double-integrator in 3D for robust control study.
    Full quadrotor dynamics can be plugged in as an extension.
    """

    def __init__(self, dt: float = 0.05, mass: float = 1.5):
        self.dt = dt
        self.mass = mass
        self.n = 6
        self.m = 3

        # Double integrator in 3D
        self.A = np.eye(6)
        self.A[0, 3] = dt
        self.A[1, 4] = dt
        self.A[2, 5] = dt

        self.B = np.zeros((6, 3))
        self.B[3, 0] = dt / mass
        self.B[4, 1] = dt / mass
        self.B[5, 2] = dt / mass

    def get_nominal(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.A.copy(), self.B.copy()

    def step(self, x: np.ndarray, u: np.ndarray, w: np.ndarray = None) -> np.ndarray:
        if w is None:
            w = np.zeros(self.n)
        return self.A @ x + self.B @ u + w

    def simulate_trajectory(
        self,
        x0: np.ndarray,
        controller,
        horizon: int = 200,
        noise_std: float = 0.01,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        states = np.zeros((self.n, horizon + 1))
        inputs = np.zeros((self.m, horizon))
        states[:, 0] = x0
        for k in range(horizon):
            u = controller.control(states[:, k])
            inputs[:, k] = u
            w = rng.normal(size=self.n) * noise_std
            states[:, k + 1] = self.step(states[:, k], u, w)
        return states, inputs


class TrajectoryTracker:
    """Reference trajectory generator and tracking error computer."""

    def __init__(self, traj_type: str = "circle"):
        self.traj_type = traj_type

    def reference(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return (position_ref, velocity_ref) at time t."""
        if self.traj_type == "circle":
            # Circle in xy plane, radius 2, period 10s
            px = 2.0 * np.cos(2.0 * np.pi * t / 10.0)
            py = 2.0 * np.sin(2.0 * np.pi * t / 10.0)
            pz = 1.0
            vx = -2.0 * (2.0 * np.pi / 10.0) * np.sin(2.0 * np.pi * t / 10.0)
            vy = 2.0 * (2.0 * np.pi / 10.0) * np.cos(2.0 * np.pi * t / 10.0)
            vz = 0.0
            return np.array([px, py, pz]), np.array([vx, vy, vz])
        elif self.traj_type == "lemniscate":
            # Figure-8
            scale = 2.0
            freq = 2.0 * np.pi / 15.0
            px = scale * np.sin(freq * t)
            py = scale * np.sin(freq * t) * np.cos(freq * t)
            pz = 1.0 + 0.3 * np.sin(freq * t * 2)
            vx = scale * freq * np.cos(freq * t)
            vy = scale * freq * (np.cos(freq * t)**2 - np.sin(freq * t)**2)
            vz = 0.3 * freq * 2 * np.cos(freq * t * 2)
            return np.array([px, py, pz]), np.array([vx, vy, vz])
        elif self.traj_type == "helix":
            px = 2.0 * np.cos(0.5 * t)
            py = 2.0 * np.sin(0.5 * t)
            pz = 0.5 * t
            vx = -1.0 * np.sin(0.5 * t)
            vy = 1.0 * np.cos(0.5 * t)
            vz = 0.5
            return np.array([px, py, pz]), np.array([vx, vy, vz])
        else:
            return np.zeros(3), np.zeros(3)

    def get_full_ref(self, dt: float, horizon: int) -> np.ndarray:
        """Get full reference trajectory array (6 x horizon+1)."""
        refs = np.zeros((6, horizon + 1))
        for k in range(horizon + 1):
            p, v = self.reference(k * dt)
            refs[:3, k] = p
            refs[3:, k] = v
        return refs
