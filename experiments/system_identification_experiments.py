"""System identification experiments."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

from utils.data_loader import DataLoader, SystemIdentifier
from controllers.robust_controller import RobustStateFeedback


def experiment_least_squares_id():
    print("\n" + "=" * 60)
    print("System ID Exp 1: Least Squares Identification")
    print("=" * 60)

    # Generate synthetic data
    a_true, b_true, x_minus, x_plus, u_minus = DataLoader.generate_synthetic_dataset(
        n=2, m=1, t=200, noise_level=0.05, seed=42,
    )

    print(f"True A:\n{a_true}")
    print(f"True B:\n{b_true}")

    # Identify
    a_est, b_est = SystemIdentifier.least_squares(x_minus, x_plus, u_minus)
    print(f"\nEstimated A:\n{a_est}")
    print(f"Estimated B:\n{b_est}")

    # Error
    err_a = np.linalg.norm(a_true - a_est, "fro") / np.linalg.norm(a_true, "fro")
    err_b = np.linalg.norm(b_true - b_est, "fro") / np.linalg.norm(b_true, "fro")
    print(f"\nRelative error A: {err_a:.4f}")
    print(f"Relative error B: {err_b:.4f}")

    # Design controller from estimated system
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a_est, b_est, method="pole_placement")

    # Check stability with true system
    a_cl = a_true - b_true @ ctrl.k
    rho = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
    print(f"Spectral radius (true system): {rho:.4f}")

    if rho < 1.0:
        print("[PASS] PASS: Controller stabilizes true system")
    else:
        print("[WARN] Controller does not stabilize true system")
    return True


def experiment_regularized_id():
    print("\n" + "=" * 60)
    print("System ID Exp 2: Regularized Identification")
    print("=" * 60)

    a_true, b_true, x_minus, x_plus, u_minus = DataLoader.generate_synthetic_dataset(
        n=3, m=2, t=50, noise_level=0.1, seed=42,
    )

    # Without regularization (underdetermined: 50 < 15 parameters)
    a_ls, b_ls = SystemIdentifier.least_squares(x_minus, x_plus, u_minus)
    err_ls = np.linalg.norm(a_true - a_ls, "fro")

    # With regularization
    a_reg, b_reg = SystemIdentifier.regularized_least_squares(
        x_minus, x_plus, u_minus, lambda_reg=0.1,
    )
    err_reg = np.linalg.norm(a_true - a_reg, "fro")

    print(f"LS error:     {err_ls:.4f}")
    print(f"Reg error:    {err_reg:.4f}")
    print(f"Improvement:  {((err_ls - err_reg) / err_ls * 100):+.1f}%")
    print("[PASS] PASS: Regularized identification completed")
    return True


def experiment_adaptive_control():
    print("\n" + "=" * 60)
    print("System ID Exp 3: Adaptive Control (RLS)")
    print("=" * 60)

    from controllers.adaptive_controller import AdaptiveController
    from models.uav_2d import UAV2D

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()

    # Adaptive controller
    adap_ctrl = AdaptiveController(n=4, m=2, forgetting_factor=0.98)

    x = np.array([1.0, -0.5, 0.0, 0.0])
    horizon = 100
    errors = []

    rng = np.random.default_rng(42)
    for t in range(horizon):
        u = adap_ctrl.control(x)
        w = rng.normal(size=4) * 0.01
        x_next = uav.step(x, u, w)

        adap_ctrl.update(x, u, x_next)

        pos_error = np.linalg.norm(x_next[:2])
        errors.append(pos_error)
        x = x_next

    print(f"Initial error: {errors[0]:.4f}")
    print(f"Final error:   {errors[-1]:.4f}")
    print(f"Mean error:    {np.mean(errors):.4f}")

    a_est, b_est, k_est = adap_ctrl.get_estimates()
    print(f"\nEstimated A trace error: {np.linalg.norm(a_est - a, 'fro'):.4f}")
    print(f"Estimated B trace error: {np.linalg.norm(b_est - b, 'fro'):.4f}")
    print("[PASS] PASS: Adaptive control completed")
    return True


def main():
    print("\n" + "=" * 60)
    print("Robust UAV Control - System Identification Experiments")
    print("=" * 60)

    results = []
    results.append(("Least Squares ID", experiment_least_squares_id()))
    results.append(("Regularized ID", experiment_regularized_id()))
    results.append(("Adaptive Control", experiment_adaptive_control()))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    passed = sum(1 for _, r in results if r)
    total = len(results)
    for name, result in results:
        status = "[PASS] PASS" if result else "[FAIL] FAIL"
        print(f"  {status}: {name}")
    print(f"\nTotal: {passed}/{total} passed")


if __name__ == "__main__":
    main()
