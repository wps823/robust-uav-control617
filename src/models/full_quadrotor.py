"""Full quadrotor dynamics model (simplified for robust control study)."""

from typing import Tuple
import numpy as np


class FullQuadrotor:
    """Full quadrotor model with position, velocity, attitude, and angular rate.

    State: x = [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r].T
    where phi, theta, psi are roll, pitch, yaw angles
    and p, q, r are angular rates.

    Input: u = [thrust, tau_phi, tau_theta, tau_psi].T

    This is a nonlinear model linearized around hover for robust control.
    """

    def __init__(self, dt: float = 0.01, mass: float = 1.5, arm_length: float = 0.25):
        self.dt = dt
        self.mass = mass
        self.arm_length = arm_length
        self.g = 9.81
        self.n = 12
        self.m = 4

        # Inertia (simplified)
        self.Ixx = 0.03
        self.Iyy = 0.03
        self.Izz = 0.06

    def get_nominal_linearization(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get linearized dynamics around hover.

        Returns:
            (A, B) linearized system matrices.
        """
        A = np.zeros((12, 12))
        B = np.zeros((12, 4))

        # Position dynamics: p_dot = v
        A[0, 3] = 1.0
        A[1, 4] = 1.0
        A[2, 5] = 1.0

        # Velocity dynamics: v_dot = g * [theta, -phi, 0] + thrust/mass
        A[3, 7] = self.g  # dvx/dtheta
        A[4, 6] = -self.g  # dvy/dphi
        B[5, 0] = 1.0 / self.mass  # dvz/dthrust

        # Attitude dynamics: angle_dot = angular_rate
        A[6, 9] = 1.0
        A[7, 10] = 1.0
        A[8, 11] = 1.0

        # Angular rate dynamics
        B[9, 1] = 1.0 / self.Ixx
        B[10, 2] = 1.0 / self.Iyy
        B[11, 3] = 1.0 / self.Izz

        # Discretize with Euler approximation
        A_d = np.eye(12) + self.dt * A
        B_d = self.dt * B

        return A_d, B_d

    def nonlinear_dynamics(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Nonlinear dynamics for simulation.

        Args:
            x: State vector.
            u: Control input [thrust, tau_phi, tau_theta, tau_psi].

        Returns:
            State derivative.
        """
        px, py, pz = x[0], x[1], x[2]
        vx, vy, vz = x[3], x[4], x[5]
        phi, theta, psi = x[6], x[7], x[8]
        p, q, r = x[9], x[10], x[11]

        thrust, tau_phi, tau_theta, tau_psi = u

        # Rotation matrix (simplified, body to world)
        R = np.array([
            [1, 0, -theta],
            [0, 1, phi],
            [theta, -phi, 1],
        ])

        # Position derivative
        dp = np.array([vx, vy, vz])

        # Velocity derivative (body frame acceleration + gravity)
        dv = R @ np.array([0, 0, thrust / self.mass]) - np.array([0, 0, self.g])

        # Attitude derivative
        dphi = p + q * np.sin(phi) * np.tan(theta) + r * np.cos(phi) * np.tan(theta)
        dtheta = q * np.cos(phi) - r * np.sin(phi)
        dpsi = q * np.sin(phi) / np.cos(theta) + r * np.cos(phi) / np.cos(theta)
        dattitude = np.array([dphi, dtheta, dpsi])

        # Angular rate derivative
        dp_ang = (tau_phi + (self.Iyy - self.Izz) * q * r) / self.Ixx
        dq_ang = (tau_theta + (self.Izz - self.Ixx) * p * r) / self.Iyy
        dr_ang = (tau_psi + (self.Ixx - self.Iyy) * p * q) / self.Izz
        domega = np.array([dp_ang, dq_ang, dr_ang])

        return np.concatenate([dp, dv, dattitude, domega])

    def step_nonlinear(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Euler integration of nonlinear dynamics."""
        dx = self.nonlinear_dynamics(x, u)
        return x + self.dt * dx

    def simulate_hover(self, controller, horizon: int = 1000,
                       noise_std: float = 0.01, seed: int = 42) -> np.ndarray:
        """Simulate hover with given controller.

        Args:
            controller: Controller with .control(x) method.
            horizon: Simulation steps.
            noise_std: Noise standard deviation.
            seed: Random seed.

        Returns:
            State trajectory.
        """
        rng = np.random.default_rng(seed)
        x = np.zeros(12)
        # Initial perturbation
        x[0:3] = rng.normal(size=3) * 0.5
        x[6:9] = rng.normal(size=3) * 0.1

        states = np.zeros((12, horizon + 1))
        states[:, 0] = x

        for k in range(horizon):
            u = controller.control(x)
            # Add gravity compensation
            u[0] += self.mass * self.g
            w = rng.normal(size=12) * noise_std
            x = self.step_nonlinear(x, u) + w * self.dt
            states[:, k + 1] = x

        return states
