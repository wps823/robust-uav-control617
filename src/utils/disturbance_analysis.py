"""Disturbance injection and robustness analysis utilities."""

from typing import Callable, Tuple, List
import numpy as np


class DisturbanceInjector:
    """Inject various types of disturbances into UAV simulations."""

    @staticmethod
    def impulse(t: int, impulse_time: int, magnitude: float = 1.0) -> np.ndarray:
        """Single impulse at impulse_time."""
        if t == impulse_time:
            return np.ones(1) * magnitude
        return np.zeros(1)

    @staticmethod
    def step(t: int, step_time: int, magnitude: float = 0.5) -> np.ndarray:
        """Step disturbance starting at step_time."""
        if t >= step_time:
            return np.ones(1) * magnitude
        return np.zeros(1)

    @staticmethod
    def sinusoidal(t: int, freq: float = 0.1, magnitude: float = 0.3) -> np.ndarray:
        """Sinusoidal disturbance."""
        return np.ones(1) * magnitude * np.sin(freq * t)

    @staticmethod
    def gaussian_white(rng: np.random.Generator, dim: int, std: float = 0.1) -> np.ndarray:
        """Gaussian white noise."""
        return rng.normal(size=dim) * std

    @staticmethod
    def wind_gust(t: int, start: int, duration: int, magnitude: float = 0.8) -> np.ndarray:
        """Wind gust: constant disturbance for a duration."""
        if start <= t < start + duration:
            return np.ones(1) * magnitude
        return np.zeros(1)


class ParameterSweep:
    """Systematic parameter sweep for robustness analysis."""

    @staticmethod
    def sweep_uncertainty(
        a0: np.ndarray,
        b0: np.ndarray,
        k: np.ndarray,
        delta_range: np.ndarray,
        n_samples: int = 100,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sweep uncertainty radius and measure stability margin.

        Args:
            a0: Nominal A.
            b0: Nominal B.
            k: Feedback gain.
            delta_range: Array of uncertainty radii to test.
            n_samples: Samples per radius.
            seed: Random seed.

        Returns:
            (delta_values, worst_rhos, stable_fractions)
        """
        rng = np.random.default_rng(seed)
        n, m = b0.shape[0], b0.shape[1]

        worst_rhos = []
        stable_fractions = []

        for delta in delta_range:
            rhos = []
            for _ in range(n_samples):
                da = rng.normal(size=(n, n)) * delta / np.sqrt(n)
                db = rng.normal(size=(n, m)) * delta / np.sqrt(m)
                a_cl = (a0 + da) - (b0 + db) @ k
                rho = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
                rhos.append(rho)

            worst_rhos.append(np.max(rhos))
            stable_fractions.append(np.mean(np.array(rhos) < 1.0))

        return delta_range, np.array(worst_rhos), np.array(stable_fractions)

    @staticmethod
    def sweep_noise_level(
        uav,
        controller,
        noise_range: np.ndarray,
        horizon: int = 100,
        n_trials: int = 20,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sweep noise level and measure tracking error.

        Returns:
            (noise_levels, mean_errors, max_errors)
        """
        mean_errors = []
        max_errors = []

        for noise_std in noise_range:
            trial_errors = []
            for trial in range(n_trials):
                rng = np.random.default_rng(seed + trial)
                x0 = np.zeros(uav.n)
                states = np.zeros((uav.n, horizon + 1))
                states[:, 0] = x0
                pos_errors = []

                for k in range(horizon):
                    u = controller.control(states[:, k])
                    w = rng.normal(size=uav.n) * noise_std
                    states[:, k + 1] = uav.step(states[:, k], u, w)
                    pos = states[:3 if uav.n >= 6 else 2, k + 1]
                    pos_errors.append(np.linalg.norm(pos))

                trial_errors.append(np.mean(pos_errors))

            mean_errors.append(np.mean(trial_errors))
            max_errors.append(np.max(trial_errors))

        return noise_range, np.array(mean_errors), np.array(max_errors)
