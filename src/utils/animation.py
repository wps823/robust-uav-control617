"""Animation generation for UAV trajectories."""

from typing import Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import io
import base64


class UAVAnimator:
    """Generate animated UAV trajectory visualizations."""

    @staticmethod
    def create_2d_trajectory_animation(
        states: np.ndarray,
        title: str = "UAV Trajectory",
        interval: int = 100,
        trail_length: int = 20,
        figsize: Tuple[int, int] = (8, 8),
    ) -> str:
        """Create animated 2D trajectory and return as base64 GIF.

        Args:
            states: State array (n x T).
            title: Animation title.
            interval: Frame interval in ms.
            trail_length: Length of trailing path.
            figsize: Figure size.

        Returns:
            Base64-encoded GIF string.
        """
        px, py = states[0, :], states[1, :]
        n_frames = len(px)

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        ax.set_xlim(px.min() - 1, px.max() + 1)
        ax.set_ylim(py.min() - 1, py.max() + 1)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")

        # Start point
        ax.scatter(px[0], py[0], c="green", s=100, marker="o", zorder=5)

        # Trajectory line
        line, = ax.plot([], [], "b-", alpha=0.6, linewidth=1.5)
        # Current position marker
        marker, = ax.plot([], [], "ro", markersize=10, zorder=5)
        # Trail
        trail, = ax.plot([], [], "c-", alpha=0.4, linewidth=2)

        def init():
            line.set_data([], [])
            marker.set_data([], [])
            trail.set_data([], [])
            return line, marker, trail

        def update(frame):
            start_idx = max(0, frame - trail_length)
            line.set_data(px[start_idx:frame+1], py[start_idx:frame+1])
            marker.set_data([px[frame]], [py[frame]])
            trail.set_data(px[start_idx:frame+1], py[start_idx:frame+1])
            return line, marker, trail

        anim = FuncAnimation(
            fig, update, frames=n_frames,
            init_func=init, blit=True, interval=interval,
        )

        buf = io.BytesIO()
        anim.save(buf, writer="pillow", fps=10)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return img_str

    @staticmethod
    def create_3d_trajectory_animation(
        states: np.ndarray,
        title: str = "3D UAV Trajectory",
        interval: int = 100,
        trail_length: int = 30,
        figsize: Tuple[int, int] = (9, 7),
    ) -> str:
        """Create animated 3D trajectory and return as base64 GIF."""
        px, py, pz = states[0, :], states[1, :], states[2, :]
        n_frames = len(px)

        fig = plt.figure(figsize=figsize, dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_xlim(px.min() - 1, px.max() + 1)
        ax.set_ylim(py.min() - 1, py.max() + 1)
        ax.set_zlim(pz.min() - 0.5, pz.max() + 0.5)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title(title)

        ax.scatter(px[0], py[0], pz[0], c="green", s=50, marker="o")

        line, = ax.plot([], [], [], "b-", alpha=0.6, linewidth=1)
        marker, = ax.plot([], [], [], "ro", markersize=6)
        trail, = ax.plot([], [], [], "c-", alpha=0.3, linewidth=2)

        def init():
            line.set_data([], [])
            line.set_3d_properties([])
            marker.set_data([], [])
            marker.set_3d_properties([])
            trail.set_data([], [])
            trail.set_3d_properties([])
            return line, marker, trail

        def update(frame):
            start_idx = max(0, frame - trail_length)
            line.set_data(px[start_idx:frame+1], py[start_idx:frame+1])
            line.set_3d_properties(pz[start_idx:frame+1])
            marker.set_data([px[frame]], [py[frame]])
            marker.set_3d_properties([pz[frame]])
            trail.set_data(px[start_idx:frame+1], py[start_idx:frame+1])
            trail.set_3d_properties(pz[start_idx:frame+1])
            return line, marker, trail

        anim = FuncAnimation(
            fig, update, frames=n_frames,
            init_func=init, blit=True, interval=interval,
        )

        buf = io.BytesIO()
        anim.save(buf, writer="pillow", fps=10)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return img_str

    @staticmethod
    def create_comparison_animation(
        states_robust: np.ndarray,
        states_nominal: np.ndarray,
        title: str = "Robust vs Nominal",
        interval: int = 100,
        figsize: Tuple[int, int] = (10, 5),
    ) -> str:
        """Side-by-side comparison animation."""
        n_frames = states_robust.shape[1]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=100)

        for ax, states, label in [(ax1, states_robust, "Robust"), (ax2, states_nominal, "Nominal")]:
            px, py = states[0, :], states[1, :]
            ax.set_xlim(min(px.min(), py.min()) - 1, max(px.max(), py.max()) + 1)
            ax.set_ylim(min(px.min(), py.min()) - 1, max(px.max(), py.max()) + 1)
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_title(label)
            ax.grid(True, alpha=0.3)
            ax.set_aspect("equal")
            ax.scatter(px[0], py[0], c="green", s=80, marker="o")

        line1, = ax1.plot([], [], "b-", alpha=0.6)
        mark1, = ax1.plot([], [], "ro", markersize=8)
        line2, = ax2.plot([], [], "b-", alpha=0.6)
        mark2, = ax2.plot([], [], "ro", markersize=8)

        def init():
            for l, m in [(line1, mark1), (line2, mark2)]:
                l.set_data([], [])
                m.set_data([], [])
            return line1, mark1, line2, mark2

        def update(frame):
            for ax, states, line, mark in [
                (ax1, states_robust, line1, mark1),
                (ax2, states_nominal, line2, mark2),
            ]:
                px, py = states[0, :], states[1, :]
                line.set_data(px[:frame+1], py[:frame+1])
                mark.set_data([px[frame]], [py[frame]])
            return line1, mark1, line2, mark2

        fig.suptitle(title, fontsize=14, fontweight="bold")
        anim = FuncAnimation(
            fig, update, frames=n_frames,
            init_func=init, blit=True, interval=interval,
        )

        buf = io.BytesIO()
        anim.save(buf, writer="pillow", fps=10)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return img_str
