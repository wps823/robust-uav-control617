"""Core algorithms for robust control.

Submodules:
    qmi: Quadratic Matrix Inequality utilities
    lmi: Linear Matrix Inequality / SDP solvers
    lyapunov: Lyapunov stability analysis
    s_procedure: S-procedure for robust certificates
    bmi_solver: BMI V-K iteration solver
"""

from .qmi import build_phi, build_n0, q0_from_n0, make_data
from .lyapunov import (
    solve_discrete_lyapunov,
    check_stability,
    spectral_radius,
    compute_iss_parameters,
    simulate_iss_trajectory,
    min_eig,
    max_eig,
)
from .s_procedure import (
    build_m_constraints,
    find_sprocedure_tau,
    lifting,
    selection_matrices,
)
from .bmi_solver import VKIterator, grid_search_robust_k
from .lmi import solve_sdp_for_feedback, solve_lyapunov_lmi, check_stability_lmi

__all__ = [
    "build_phi", "build_n0", "q0_from_n0", "make_data",
    "solve_discrete_lyapunov", "check_stability", "spectral_radius",
    "compute_iss_parameters", "simulate_iss_trajectory",
    "min_eig", "max_eig",
    "build_m_constraints", "find_sprocedure_tau", "lifting", "selection_matrices",
    "VKIterator", "grid_search_robust_k",
    "solve_sdp_for_feedback", "solve_lyapunov_lmi", "check_stability_lmi",
]
