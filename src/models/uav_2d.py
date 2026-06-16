"""2D UAV (drone) model for robust control."""

from typing import Tuple
import numpy as np


class UAV2D:
    """Discrete-time 2D UAV model with position and velocity states.

    State: x = [px, py, vx, vy].T
    Input: u = [ax, ay].T (acceleration)

    Dynamics: x_{k+1} = A x_k + B u_k + w_k
    """

    def __init__(self, dt: float = 0.1, mass: float = 1.0):
        """Initialize UAV model.

        Args:
            dt: Sampling time [s].
            mass: Mass [kg].
        """
        self.dt = dt
        self.mass = mass
        self.n = 4  # state dim
        self.m = 2  # input dim

        # Nominal dynamics: double integrator
        self.A = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.B = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [dt / mass, 0.0],
                [0.0, dt / mass],
            ]
        )

    def get_nominal(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return nominal (A, B) matrices."""
        return self.A.copy(), self.B.copy()

    def generate_data(
        self,
        t: int = 20,
        eps: float = 0.05,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate trajectory data with bounded noise.

        Args:
            t: Number of time steps.
            eps: Noise bound.
            seed: Random seed.

        Returns:
            (A, B, X_minus, X_plus, U_minus, W)
        """
        rng = np.random.default_rng(seed)
        a, b = self.get_nominal()

        # Random excitation inputs
        u_minus = rng.normal(size=(self.m, t)) * 2.0

        # Random initial states
        x_minus = rng.normal(size=(self.n, t)) * 0.5

        # Bounded noise
        w = np.column_stack(
            [
                _norm_scaled(rng, (self.n, 1), eps).ravel()
                for _ in range(t)
            ]
        )

        x_plus = a @ x_minus + b @ u_minus + w
        return a, b, x_minus, x_plus, u_minus, w

    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        w: np.ndarray = None,
    ) -> np.ndarray:
        """Simulate one step.

        Args:
            x: Current state.
            u: Control input.
            w: Process noise (optional).

        Returns:
            Next state.
        """
        if w is None:
            w = np.zeros(self.n)
        return self.A @ x + self.B @ u + w

    def simulate_trajectory(
        self,
        x0: np.ndarray,
        controller,
        horizon: int = 100,
        noise_std: float = 0.01,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate closed-loop trajectory.

        Args:
            x0: Initial state.
            controller: Controller object with .control(x) method.
            horizon: Simulation length.
            noise_std: Noise standard deviation.
            seed: Random seed.

        Returns:
            (states, inputs) arrays of shape (n, horizon+1) and (m, horizon).
        """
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


def _norm_scaled(
    rng: np.random.Generator,
    shape: Tuple[int, int],
    radius: float,
) -> np.ndarray:
    """Random vector with bounded norm."""
    raw = rng.normal(size=shape)
    return raw / max(np.linalg.norm(raw, 2), 1e-12) * rng.uniform(0.0, radius)
