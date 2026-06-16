"""Data loading and preprocessing for system identification."""

from typing import Tuple, Optional
import numpy as np


class DataLoader:
    """Load and preprocess flight data for system identification."""

    @staticmethod
    def from_csv(filepath: str, state_cols: list, input_cols: list) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load data from CSV file.

        Args:
            filepath: Path to CSV file.
            state_cols: Column names for states.
            input_cols: Column names for inputs.

        Returns:
            (X_minus, X_plus, U) data matrices.
        """
        try:
            import pandas as pd
            df = pd.read_csv(filepath)
            states = df[state_cols].values.T
            inputs = df[input_cols].values.T
            x_minus = states[:, :-1]
            x_plus = states[:, 1:]
            u_minus = inputs[:, :-1]
            return x_minus, x_plus, u_minus
        except ImportError:
            raise ImportError("pandas required for CSV loading. Install with: pip install pandas")

    @staticmethod
    def from_numpy(x_minus: np.ndarray, x_plus: np.ndarray, u_minus: np.ndarray,
                   normalize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Preprocess numpy data.

        Args:
            x_minus: State data (n x t).
            x_plus: Next state data (n x t).
            u_minus: Input data (m x t).
            normalize: Whether to normalize.

        Returns:
            (X_minus, X_plus, U, stats)
        """
        stats = {}

        if normalize:
            x_mean = np.mean(x_minus, axis=1, keepdims=True)
            x_std = np.std(x_minus, axis=1, keepdims=True) + 1e-8
            u_mean = np.mean(u_minus, axis=1, keepdims=True)
            u_std = np.std(u_minus, axis=1, keepdims=True) + 1e-8

            x_minus_norm = (x_minus - x_mean) / x_std
            x_plus_norm = (x_plus - x_mean) / x_std
            u_minus_norm = (u_minus - u_mean) / u_std

            stats = {
                "x_mean": x_mean,
                "x_std": x_std,
                "u_mean": u_mean,
                "u_std": u_std,
            }
            return x_minus_norm, x_plus_norm, u_minus_norm, stats

        return x_minus, x_plus, u_minus, stats

    @staticmethod
    def estimate_noise_bound(x_minus: np.ndarray, x_plus: np.ndarray,
                             u_minus: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        """Estimate noise bound from residuals.

        w = x_plus - A x_minus - B u_minus
        """
        residuals = x_plus - a @ x_minus - b @ u_minus
        return float(np.max(np.linalg.norm(residuals, axis=0)))

    @staticmethod
    def generate_synthetic_dataset(
        n: int = 2,
        m: int = 1,
        t: int = 100,
        noise_level: float = 0.05,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate a synthetic dataset for testing.

        Returns:
            (A_true, B_true, X_minus, X_plus, U_minus)
        """
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(n, n)) * 0.3
        # Make stable
        a = a / (np.max(np.abs(np.linalg.eigvals(a))) + 0.5)
        b = rng.normal(size=(n, m)) * 0.3

        u_minus = rng.normal(size=(m, t))
        x_minus = rng.normal(size=(n, t)) * 0.5

        w = rng.normal(size=(n, t)) * noise_level
        x_plus = a @ x_minus + b @ u_minus + w

        return a, b, x_minus, x_plus, u_minus


class SystemIdentifier:
    """Least-squares system identification from data."""

    @staticmethod
    def least_squares(x_minus: np.ndarray, x_plus: np.ndarray, u_minus: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Identify (A, B) via least squares.

        Solve: [A, B] = argmin ||X_plus - [A, B] [X_minus; U_minus]||^2

        Args:
            x_minus: State data (n x t).
            x_plus: Next state data (n x t).
            u_minus: Input data (m x t).

        Returns:
            (A, B)
        """
        z = np.vstack([x_minus, u_minus])  # (n+m) x t
        ab = x_plus @ np.linalg.pinv(z)
        n = x_minus.shape[0]
        a = ab[:, :n]
        b = ab[:, n:]
        return a, b

    @staticmethod
    def regularized_least_squares(x_minus: np.ndarray, x_plus: np.ndarray, u_minus: np.ndarray,
                                  lambda_reg: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        """Ridge-regularized system identification.

        Args:
            x_minus, x_plus, u_minus: Data matrices.
            lambda_reg: Regularization parameter.

        Returns:
            (A, B)
        """
        z = np.vstack([x_minus, u_minus])
        n = x_minus.shape[0]
        m = u_minus.shape[0]

        # Regularized least squares
        reg = lambda_reg * np.eye(n + m)
        ab = x_plus @ z.T @ np.linalg.inv(z @ z.T + reg)
        a = ab[:, :n]
        b = ab[:, n:]
        return a, b
