"""Generate all plots for the project."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback
from core.lyapunov import compute_iss_parameters, simulate_iss_trajectory
from utils.visualization import (
    plot_iss_convergence,
    plot_uav_trajectory,
    plot_uncertainty_ellipses,
    plot_phase_portrait,
)
from utils.advanced_viz import plot_robustness_margin, plot_lyapunov_level_sets

OUTPUT_DIR = Path(__file__).parent.parent / "assets"


def generate_iss_plot():
    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a0, b0, method="pole_placement")
    k = ctrl.k

    alpha, beta, rho, gamma, lam_max, lam_min = compute_iss_parameters(
        a0, b0, k, 0.015, 0.015, n_samples=500, seed=42,
    )
    x0 = np.array([1.0, -0.7])
    norms, bounds = simulate_iss_trajectory(
        a0, b0, k, 0.015, 0.015, x0, 0.006, 80,
        rho, gamma, lam_max, lam_min, seed=43,
    )
    fig = plot_iss_convergence(norms, bounds)
    fig.savefig(OUTPUT_DIR / "iss_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Generated: iss_convergence.png")


def generate_uav_trajectory_plot():
    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="lqr")
    x0 = np.array([2.0, -1.0, 0.0, 0.0])
    states, _ = uav.simulate_trajectory(x0, ctrl, horizon=100, noise_std=0.02, seed=42)
    fig = plot_uav_trajectory(states, title="UAV 2D Trajectory")
    fig.savefig(OUTPUT_DIR / "uav_trajectory.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Generated: uav_trajectory.png")


def generate_pole_uncertainty_plot():
    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="lqr")
    fig = plot_uncertainty_ellipses(
        a, b, ctrl.k, 0.05, 0.04, n_samples=150, seed=42,
    )
    fig.savefig(OUTPUT_DIR / "pole_uncertainty.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Generated: pole_uncertainty.png")


def generate_phase_portrait():
    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="lqr")
    fig = plot_phase_portrait(a, b, ctrl.k, xlim=(-2, 2), ylim=(-2, 2), grid_points=20)
    fig.savefig(OUTPUT_DIR / "phase_portrait.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Generated: phase_portrait.png")


def generate_robustness_margin_plot():
    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="lqr")
    delta_range = np.linspace(0, 0.3, 30)
    fig = plot_robustness_margin(a, b, ctrl.k, delta_range)
    fig.savefig(OUTPUT_DIR / "robustness_margin.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Generated: robustness_margin.png")


def generate_lyapunov_level_sets():
    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a0, b0, method="pole_placement")
    a_cl = a0 - b0 @ ctrl.k
    from core.lyapunov import solve_discrete_lyapunov
    p = solve_discrete_lyapunov(a_cl, np.eye(2))
    fig = plot_lyapunov_level_sets(a_cl, p)
    fig.savefig(OUTPUT_DIR / "lyapunov_level_sets.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Generated: lyapunov_level_sets.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating all plots...")
    print("-" * 40)
    generate_iss_plot()
    generate_uav_trajectory_plot()
    generate_pole_uncertainty_plot()
    generate_phase_portrait()
    generate_robustness_margin_plot()
    generate_lyapunov_level_sets()
    print("-" * 40)
    print(f"All plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
