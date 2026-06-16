"""Advanced visualization for robust control analysis."""

from typing import Tuple, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_bode_magnitude(a: np.ndarray, b: np.ndarray, k: np.ndarray,
                        omega_range: np.ndarray, title: str = "Bode Magnitude") -> plt.Figure:
    """Plot Bode magnitude of the sensitivity function.

    Args:
        a: State matrix.
        b: Input matrix.
        k: Feedback gain.
        omega_range: Frequency range [rad/s].
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    from .frequency_analysis import compute_singular_values

    svs = compute_singular_values(a, b, k, omega_range)
    mag_db = 20 * np.log10(np.maximum(svs, 1e-10))

    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.semilogx(omega_range, mag_db, "b-", linewidth=2)
    ax.axhline(y=0, color="r", linestyle="--", alpha=0.5, label="0 dB")
    ax.set_xlabel("Frequency [rad/s]", fontsize=12)
    ax.set_ylabel("Magnitude [dB]", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_nyquist(a: np.ndarray, b: np.ndarray, k: np.ndarray,
                omega_range: np.ndarray, title: str = "Nyquist Plot") -> plt.Figure:
    """Plot Nyquist diagram of the loop transfer function.

    Args:
        a: State matrix.
        b: Input matrix.
        k: Feedback gain.
        omega_range: Frequency range [rad/s].
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    a_cl = a - b @ k
    n = a_cl.shape[0]

    real_parts = []
    imag_parts = []

    for omega in omega_range:
        z = np.exp(1j * omega)
        try:
            ltf = k @ np.linalg.inv(z * np.eye(n) - a) @ b
            real_parts.append(np.real(ltf).ravel()[0])
            imag_parts.append(np.imag(ltf).ravel()[0])
        except np.linalg.LinAlgError:
            real_parts.append(0)
            imag_parts.append(0)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    ax.plot(real_parts, imag_parts, "b-", linewidth=2, label="Nyquist path")
    ax.plot(real_parts, [-y for y in imag_parts], "b--", linewidth=1, alpha=0.5, label="Mirror")
    ax.scatter([-1], [0], c="red", s=100, marker="x", zorder=5, label="Critical point")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Real", fontsize=12)
    ax.set_ylabel("Imaginary", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def plot_lyapunov_level_sets(a_cl: np.ndarray, p: np.ndarray,
                             xlim: Tuple[float, float] = (-2, 2),
                             ylim: Tuple[float, float] = (-2, 2),
                             levels: Optional[list] = None) -> plt.Figure:
    """Plot Lyapunov function level sets for a 2D system.

    Args:
        a_cl: Closed-loop system matrix (2x2).
        p: Lyapunov matrix (2x2).
        xlim: x-axis limits.
        ylim: y-axis limits.
        levels: Contour levels.

    Returns:
        Matplotlib figure.
    """
    if a_cl.shape[0] != 2:
        raise ValueError("Only 2D systems supported")

    x = np.linspace(xlim[0], xlim[1], 200)
    y = np.linspace(ylim[0], ylim[1], 200)
    X, Y = np.meshgrid(x, y)

    # V(x) = x.T P x
    V = p[0, 0] * X**2 + 2 * p[0, 1] * X * Y + p[1, 1] * Y**2

    if levels is None:
        levels = np.logspace(-1, 1, 10)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    cs = ax.contour(X, Y, V, levels=levels, cmap="viridis")
    ax.clabel(cs, inline=True, fontsize=8)

    # Plot vector field
    U = a_cl[0, 0] * X + a_cl[0, 1] * Y
    Vf = a_cl[1, 0] * X + a_cl[1, 1] * Y
    ax.quiver(X[::10, ::10], Y[::10, ::10], U[::10, ::10], Vf[::10, ::10],
              alpha=0.4, scale=50, color="gray")

    ax.set_xlabel("x_1", fontsize=12)
    ax.set_ylabel("x_2", fontsize=12)
    ax.set_title("Lyapunov Level Sets", fontsize=14, fontweight="bold")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def plot_robustness_margin(a: np.ndarray, b: np.ndarray, k: np.ndarray,
                           delta_range: np.ndarray, title: str = "Robustness Margin") -> plt.Figure:
    """Plot how spectral radius varies with uncertainty.

    Args:
        a: Nominal state matrix.
        b: Nominal input matrix.
        k: Feedback gain.
        delta_range: Array of uncertainty radii.
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    rng = np.random.default_rng(42)
    n, m = b.shape[0], b.shape[1]

    worst_rhos = []
    mean_rhos = []

    for delta in delta_range:
        rhos = []
        for _ in range(100):
            da = rng.normal(size=(n, n)) * delta / np.sqrt(n)
            db = rng.normal(size=(n, m)) * delta / np.sqrt(m)
            a_cl = (a + da) - (b + db) @ k
            rho = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
            rhos.append(rho)
        worst_rhos.append(np.max(rhos))
        mean_rhos.append(np.mean(rhos))

    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.fill_between(delta_range, 0, worst_rhos, alpha=0.2, color="blue", label="Worst case")
    ax.plot(delta_range, worst_rhos, "b-", linewidth=2, label="Worst spectral radius")
    ax.plot(delta_range, mean_rhos, "g--", linewidth=2, label="Mean spectral radius")
    ax.axhline(y=1.0, color="r", linestyle="--", linewidth=2, label="Stability boundary")

    # Find stability margin
    margin_idx = np.where(np.array(worst_rhos) < 1.0)[0]
    if len(margin_idx) > 0:
        margin = delta_range[margin_idx[-1]]
        ax.axvline(x=margin, color="orange", linestyle=":", linewidth=2, label=f"Margin: {margin:.3f}")

    ax.set_xlabel("Uncertainty radius", fontsize=12)
    ax.set_ylabel("Spectral radius", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cost_surface(a: np.ndarray, b: np.ndarray,
                      k1_range: np.ndarray, k2_range: np.ndarray,
                      title: str = "Cost Surface") -> plt.Figure:
    """Plot control cost surface over K space (for 2D systems).

    Args:
        a: State matrix (2x2).
        b: Input matrix (2x1).
        k1_range: Range for K[0,0].
        k2_range: Range for K[0,1].
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    if a.shape[0] != 2 or b.shape[1] != 1:
        raise ValueError("Only 2D SISO systems supported")

    Q = np.eye(2)
    R = np.array([[0.1]])

    K1, K2 = np.meshgrid(k1_range, k2_range)
    costs = np.zeros_like(K1)

    for i in range(len(k2_range)):
        for j in range(len(k1_range)):
            k = np.array([[K1[i, j], K2[i, j]]])
            a_cl = a - b @ k
            if np.max(np.abs(np.linalg.eigvals(a_cl))) < 1.0:
                try:
                    p = np.linalg.solve(np.eye(4) - np.kron(a_cl.T, a_cl.T), (Q + k.T @ R @ k).reshape(-1))
                    P = p.reshape((2, 2))
                    costs[i, j] = np.trace(P)
                except np.linalg.LinAlgError:
                    costs[i, j] = np.inf
            else:
                costs[i, j] = np.inf

    costs = np.clip(costs, 0, np.percentile(costs[costs < np.inf], 95) if np.any(costs < np.inf) else 100)

    fig = plt.figure(figsize=(10, 8), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(K1, K2, costs, cmap="viridis", alpha=0.8)
    ax.set_xlabel("K[0,0]", fontsize=12)
    ax.set_ylabel("K[0,1]", fontsize=12)
    ax.set_zlabel("Cost", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig
