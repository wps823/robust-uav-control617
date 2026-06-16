"""Reinforcement Learning interface for robust control.

This module provides a Gym-like environment wrapper for training
RL agents on the UAV control task, with the robust controller
as a safety baseline.
"""

from typing import Tuple, Optional
import numpy as np


class RobustControlEnv:
    """Gym-like environment for UAV robust control.

    Action: adjustment to nominal robust controller gain.
    State: current UAV state.
    Reward: negative position error + control effort penalty.
    """

    def __init__(
        self,
        uav,
        robust_controller,
        horizon: int = 100,
        noise_std: float = 0.02,
        seed: int = 42,
    ):
        self.uav = uav
        self.robust_controller = robust_controller
        self.horizon = horizon
        self.noise_std = noise_std
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.state = None
        self.step_count = 0
        self.max_steps = horizon

    def reset(self) -> np.ndarray:
        """Reset environment."""
        self.rng = np.random.default_rng(self.seed)
        self.state = np.zeros(self.uav.n)
        self.step_count = 0
        return self.state.copy()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """Take one step.

        Args:
            action: Perturbation to add to robust control input.

        Returns:
            (next_state, reward, done, info)
        """
        # Base control from robust controller
        u_base = self.robust_controller.control(self.state)

        # Add RL action (perturbation)
        u = u_base + action
        u = np.clip(u, -5.0, 5.0)

        # Add noise
        w = self.rng.normal(size=self.uav.n) * self.noise_std

        # Step
        next_state = self.uav.step(self.state, u, w)

        # Reward: negative position error - control effort
        pos_error = np.linalg.norm(next_state[:2])
        control_effort = np.linalg.norm(u)**2
        reward = -pos_error - 0.01 * control_effort

        self.step_count += 1
        done = self.step_count >= self.max_steps

        self.state = next_state
        return next_state.copy(), reward, done, {
            "pos_error": pos_error,
            "control_effort": control_effort,
        }

    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        return (self.uav.n,)

    @property
    def action_space_shape(self) -> Tuple[int, ...]:
        return (self.uav.m,)


class SafeRLWrapper:
    """Wrapper that ensures RL actions stay within robust stability region.

    Uses the robust controller as a safety shield.
    """

    def __init__(self, env: RobustControlEnv, safety_margin: float = 0.1):
        self.env = env
        self.safety_margin = safety_margin

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """Step with safety check."""
        # Clip action to stay within safety margin
        safe_action = np.clip(action, -self.safety_margin, self.safety_margin)
        return self.env.step(safe_action)

    def reset(self) -> np.ndarray:
        return self.env.reset()
