"""
Example 2: ISS Analysis

Demonstrates Input-to-State Stability parameter computation and trajectory bounds.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from controllers.robust_controller import RobustStateFeedback
from core.lyapunov import compute_iss_parameters, simulate_iss_trajectory


def main():
    # Simplified 2D system
    A0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    B0 = np.array([[0.18], [0.12]])

    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(A0, B0, method="pole_placement")
    K = ctrl.k

    # Compute ISS parameters
    alpha, beta, rho, gamma, lam_max, lam_min = compute_iss_parameters(
        A0, B0, K, delta_a=0.015, delta_b=0.015, n_samples=500, seed=42,
    )

    print("ISS Parameters:")
    print(f"  alpha = {alpha:.4f}")
    print(f"  beta  = {beta:.4f}")
    print(f"  rho   = {rho:.4f}")
    print(f"  gamma = {gamma:.4f}")

    # Simulate and check bound
    x0 = np.array([1.0, -0.7])
    w_sup = 0.006
    norms, bounds = simulate_iss_trajectory(
        A0, B0, K, 0.015, 0.015, x0, w_sup, 80,
        rho, gamma, lam_max, lam_min, seed=43,
    )

    print(f"\nTrajectory respects ISS bound: {norms[-1] <= bounds[-1] + 1e-8}")
    print(f"  Final state norm: {norms[-1]:.6f}")
    print(f"  Final ISS bound:  {bounds[-1]:.6f}")


if __name__ == "__main__":
    main()
