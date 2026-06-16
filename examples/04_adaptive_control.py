"""
Example 4: Adaptive Control

Demonstrates Recursive Least Squares (RLS) adaptive controller.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from models.uav_2d import UAV2D
from controllers.adaptive_controller import AdaptiveController


def main():
    uav = UAV2D(dt=0.1, mass=1.0)
    A_true, B_true = uav.get_nominal()

    adap_ctrl = AdaptiveController(n=4, m=2, forgetting_factor=0.98)

    x = np.array([1.0, -0.5, 0.0, 0.0])
    errors = []

    rng = np.random.default_rng(42)
    for t in range(100):
        u = adap_ctrl.control(x)
        w = rng.normal(size=4) * 0.01
        x_next = uav.step(x, u, w)
        adap_ctrl.update(x, u, x_next)
        errors.append(np.linalg.norm(x_next[:2]))
        x = x_next

    print(f"Adaptive Control Results:")
    print(f"  Initial error: {errors[0]:.4f}")
    print(f"  Final error:   {errors[-1]:.4f}")
    print(f"  Mean error:    {np.mean(errors):.4f}")

    A_est, B_est, K_est = adap_ctrl.get_estimates()
    print(f"\nParameter estimation error:")
    print(f"  A error: {np.linalg.norm(A_est - A_true, 'fro'):.4f}")
    print(f"  B error: {np.linalg.norm(B_est - B_true, 'fro'):.4f}")


if __name__ == "__main__":
    main()
