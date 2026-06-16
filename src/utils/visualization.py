"""Visualization utilities for robust control analysis."""

from typing import List, Tuple, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import io
import base64


def plot_iss_convergence(
    norms: List[float],
    bounds: List[float],
    title: str = "ISS Convergence Analysis",
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """Plot state norm vs ISS bound over time.

    Args:
        norms: State norms over time.
        bounds: ISS upper bounds over time.
        title: Plot title.
        figsize: Figure size.

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    t = np.arange(len(norms))

    ax.plot(t, norms, "b-", linewidth=2, label="State norm ||x(t)||", alpha=0.8)
    ax.plot(t, bounds, "r--", linewidth=2, label="ISS upper bound", alpha=0.8)
    ax.fill_between(t, 0, bounds, alpha=0.1, color="red")

    ax.set_xlabel("Time step", fontsize=12)
    ax.set_ylabel("Norm", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(norms) - 1)

    fig.tight_layout()
    return fig


def plot_uav_trajectory(
    states: np.ndarray,
    title: str = "UAV 2D Trajectory",
    figsize: Tuple[int, int] = (8, 8),
    target: Optional[np.ndarray] = None,
) -> plt.Figure:
    """Plot 2D UAV trajectory.

    Args:
        states: State array (n x T) with [px, py, vx, vy].
        title: Plot title.
        figsize: Figure size.
        target: Target position [px, py] (optional).

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=120)

    px, py = states[0, :], states[1, :]

    # Trajectory with color gradient
    points = np.array([px, py]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    from matplotlib.collections import LineCollection
    lc = LineCollection(segments, cmap="viridis", linewidths=2)
    lc.set_array(np.arange(len(px)))
    ax.add_collection(lc)

    # Start and end markers
    ax.scatter(px[0], py[0], c="green", s=150, marker="o", zorder=5, label="Start")
    ax.scatter(px[-1], py[-1], c="red", s=150, marker="X", zorder=5, label="End")

    if target is not None:
        ax.scatter(target[0], target[1], c="gold", s=200, marker="*", zorder=5, label="Target")

    ax.set_xlabel("x [m]", fontsize=12)
    ax.set_ylabel("y [m]", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # Auto-scale with padding
    margin = max(np.ptp(px), np.ptp(py)) * 0.1 + 0.5
    ax.set_xlim(px.min() - margin, px.max() + margin)
    ax.set_ylim(py.min() - margin, py.max() + margin)

    fig.tight_layout()
    return fig


def plot_uncertainty_ellipses(
    a0: np.ndarray,
    b0: np.ndarray,
    k: np.ndarray,
    delta_a: float,
    delta_b: float,
    n_samples: int = 100,
    seed: int = 42,
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Visualize closed-loop pole uncertainty via sampling.

    Args:
        a0: Nominal A.
        b0: Nominal B.
        k: Feedback gain.
        delta_a: A-uncertainty.
        delta_b: B-uncertainty.
        n_samples: Number of samples.
        seed: Random seed.
        figsize: Figure size.

    Returns:
        Matplotlib figure.
    """
    rng = np.random.default_rng(seed)
    n, m = b0.shape[0], b0.shape[1]

    poles_nom = np.linalg.eigvals(a0 - b0 @ k)
    poles_sample = []

    for _ in range(n_samples):
        da = _norm_scaled(rng, (n, n), delta_a)
        db = _norm_scaled(rng, (n, m), delta_b)
        a_cl = (a0 + da) - (b0 + db) @ k
        poles_sample.append(np.linalg.eigvals(a_cl))

    poles_sample = np.array(poles_sample)

    fig, ax = plt.subplots(figsize=figsize, dpi=120)

    # Unit circle
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "k--", linewidth=1.5, alpha=0.5, label="Unit circle")

    # Nominal poles
    ax.scatter(poles_nom.real, poles_nom.imag, c="red", s=120, marker="X", zorder=5, label="Nominal poles")

    # Sampled poles
    sampled_real = np.array([p.real for sample in poles_sample for p in sample]).ravel()
    sampled_imag = np.array([p.imag for sample in poles_sample for p in sample]).ravel()
    ax.scatter(sampled_real, sampled_imag,
               c="blue", s=20, alpha=0.3, label="Sampled poles")
    ax.set_xlabel("Real", fontsize=12)
    ax.set_ylabel("Imaginary", fontsize=12)
    ax.set_title("Closed-Loop Pole Uncertainty", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)

    fig.tight_layout()
    return fig


def plot_phase_portrait(
    a0: np.ndarray,
    b0: np.ndarray,
    k: np.ndarray,
    xlim: Tuple[float, float] = (-2, 2),
    ylim: Tuple[float, float] = (-2, 2),
    grid_points: int = 20,
    figsize: Tuple[int, int] = (8, 8),
) -> plt.Figure:
    """Plot phase portrait of closed-loop system (first 2 states).

    Args:
        a0: State matrix.
        b0: Input matrix.
        k: Feedback gain.
        xlim: x-axis limits.
        ylim: y-axis limits.
        grid_points: Number of grid points.
        figsize: Figure size.

    Returns:
        Matplotlib figure.
    """
    a_cl = a0 - b0 @ k
    x = np.linspace(xlim[0], xlim[1], grid_points)
    y = np.linspace(ylim[0], ylim[1], grid_points)
    X, Y = np.meshgrid(x, y)

    # Compute vector field (first 2 states)
    U = np.zeros_like(X)
    V = np.zeros_like(Y)

    for i in range(grid_points):
        for j in range(grid_points):
            state = np.zeros(a0.shape[0])
            state[0] = X[i, j]
            state[1] = Y[i, j]
            dx = a_cl @ state
            U[i, j] = dx[0]
            V[i, j] = dx[1]

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.quiver(X, Y, U, V, alpha=0.6)
    ax.set_xlabel("x_1", fontsize=12)
    ax.set_ylabel("x_2", fontsize=12)
    ax.set_title("Phase Portrait (Closed-Loop)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)

    fig.tight_layout()
    return fig


def fig_to_base64(fig: plt.Figure) -> str:
    """Convert matplotlib figure to base64-encoded PNG string.

    Args:
        fig: Matplotlib figure.

    Returns:
        Base64 string for embedding in HTML.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return img_str


def _norm_scaled(
    rng: np.random.Generator,
    shape: Tuple[int, int],
    radius: float,
) -> np.ndarray:
    """Random matrix with bounded norm."""
    raw = rng.normal(size=shape)
    return raw / max(np.linalg.norm(raw, 2), 1e-12) * rng.uniform(0.0, radius)

