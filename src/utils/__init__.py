"""Utility modules for robust UAV control.

Submodules:
    visualization: Matplotlib plotting utilities
    animation: GIF animation generation
    disturbance_analysis: Disturbance injection and parameter sweeps
    frequency_analysis: Frequency domain analysis (Bode, Nyquist)
    advanced_viz: Advanced visualization (Lyapunov level sets, cost surfaces)
    data_loader: Data loading and system identification
"""

from .visualization import (
    plot_iss_convergence,
    plot_uav_trajectory,
    plot_uncertainty_ellipses,
    plot_phase_portrait,
    fig_to_base64,
)
from .animation import UAVAnimator
from .disturbance_analysis import DisturbanceInjector, ParameterSweep
from .frequency_analysis import (
    compute_singular_values,
    compute_complementary_sensitivity,
    compute_robustness_margin,
)
from .data_loader import DataLoader, SystemIdentifier

__all__ = [
    "plot_iss_convergence", "plot_uav_trajectory",
    "plot_uncertainty_ellipses", "plot_phase_portrait", "fig_to_base64",
    "UAVAnimator",
    "DisturbanceInjector", "ParameterSweep",
    "compute_singular_values", "compute_complementary_sensitivity", "compute_robustness_margin",
    "DataLoader", "SystemIdentifier",
]
