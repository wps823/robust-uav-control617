"""
Example 1: Basic UAV Control

Demonstrates the simplest possible robust controller design and simulation.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback


def main():
    # Create UAV model
    uav = UAV2D(dt=0.1, mass=1.0)
    A, B = uav.get_nominal()
    print(f"UAV model: state dim={A.shape[0]}, input dim={B.shape[1]}")

    # Design robust controller
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(A, B, method="lqr")
    print(f"Controller K:\n{ctrl.k}")

    # Check stability
    is_stable, worst_rho = ctrl.check_robust_stability(
        A, B, delta_a=0.05, delta_b=0.04, n_samples=200, seed=42,
    )
    print(f"Robustly stable: {is_stable} (worst rho={worst_rho:.4f})")

    # Simulate
    x0 = np.array([2.0, -1.0, 0.0, 0.0])
    states, inputs = uav.simulate_trajectory(
        x0, ctrl, horizon=100, noise_std=0.02, seed=42,
    )
    print(f"Final position: ({states[0,-1]:.3f}, {states[1,-1]:.3f})")
    print(f"Max error: {np.max(np.linalg.norm(states[:2,:], axis=0)):.3f}")


if __name__ == "__main__":
    main()
