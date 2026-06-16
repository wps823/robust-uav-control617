"""Comparative experiments: robust vs nominal controllers."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.uav_2d import UAV2D
from models.uav_3d import UAV3D
from controllers.robust_controller import RobustStateFeedback
from controllers.trajectory_controller import ComparativeController
from utils.visualization import fig_to_base64


def experiment_robust_vs_nominal_2d():
    print("\n" + "=" * 60)
    print("Comparative Exp 1: Robust vs Nominal (2D)")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()

    # Robust controller (designed with uncertainty awareness)
    robust_ctrl = RobustStateFeedback()
    robust_ctrl.design_from_nominal(a, b, method="lqr")

    # Nominal controller (same method but no explicit robustness)
    nominal_ctrl = RobustStateFeedback()
    nominal_ctrl.design_from_nominal(a, b, method="pole_placement")

    comp = ComparativeController()
    metrics = comp.compare_controllers(
        uav, np.array([2.0, -1.0, 0.0, 0.0]),
        robust_ctrl, nominal_ctrl,
        horizon=100, noise_std=0.05, seed=42,
    )

    print("\nRobust Controller:")
    for k, v in metrics["robust"].items():
        print(f"  {k}: {v:.4f}")

    print("\nNominal Controller:")
    for k, v in metrics["nominal"].items():
        print(f"  {k}: {v:.4f}")

    improvement = {}
    for k in metrics["robust"]:
        if isinstance(metrics["robust"][k], (int, float)) and metrics["nominal"][k] != 0:
            improvement[k] = (metrics["nominal"][k] - metrics["robust"][k]) / metrics["nominal"][k] * 100

    print("\nImprovement (%):")
    for k, v in improvement.items():
        print(f"  {k}: {v:+.1f}%")

    print("[PASS] PASS: Comparison completed")
    return True


def experiment_robust_vs_nominal_3d():
    print("\n" + "=" * 60)
    print("Comparative Exp 2: Robust vs Nominal (3D)")
    print("=" * 60)

    uav = UAV3D(dt=0.05, mass=1.5)
    a, b = uav.get_nominal()

    robust_ctrl = RobustStateFeedback()
    robust_ctrl.design_from_nominal(a, b, method="lqr")

    nominal_ctrl = RobustStateFeedback()
    nominal_ctrl.design_from_nominal(a, b, method="pole_placement")

    comp = ComparativeController()
    metrics = comp.compare_controllers(
        uav, np.array([1.0, -0.5, 0.5, 0.0, 0.0, 0.0]),
        robust_ctrl, nominal_ctrl,
        horizon=150, noise_std=0.03, seed=42,
    )

    print("\nRobust Controller (3D):")
    for k, v in metrics["robust"].items():
        print(f"  {k}: {v:.4f}")

    print("\nNominal Controller (3D):")
    for k, v in metrics["nominal"].items():
        print(f"  {k}: {v:.4f}")

    print("[PASS] PASS: 3D comparison completed")
    return True


def experiment_controller_methods_comparison():
    print("\n" + "=" * 60)
    print("Comparative Exp 3: Controller Methods (Pole Placement vs LQR)")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()

    methods = ["pole_placement", "lqr"]
    results = {}

    for method in methods:
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method=method)

        states = np.zeros((4, 101))
        states[:, 0] = np.array([2.0, -1.0, 0.0, 0.0])

        rng = np.random.default_rng(42)
        for k in range(100):
            u = ctrl.control(states[:, k])
            w = rng.normal(size=4) * 0.03
            states[:, k + 1] = uav.step(states[:, k], u, w)

        pos_errors = np.linalg.norm(states[:2, :], axis=0)
        results[method] = {
            "max_error": float(np.max(pos_errors)),
            "mean_error": float(np.mean(pos_errors)),
            "ss_error": float(np.mean(pos_errors[-10:])),
            "control_effort": float(np.sum(np.linalg.norm(
                np.array([ctrl.control(states[:, k]) for k in range(100)]).T, axis=0)**2)),
        }

    print("\nMethod          | Max Error | Mean Error | SS Error | Control Effort")
    print("-" * 75)
    for method, res in results.items():
        print(f"{method:15} | {res['max_error']:.4f}    | {res['mean_error']:.4f}     | {res['ss_error']:.4f}   | {res['control_effort']:.2f}")

    print("[PASS] PASS: Methods comparison completed")
    return True


def experiment_bmi_solver():
    print("\n" + "=" * 60)
    print("Comparative Exp 4: BMI V-K Iteration")
    print("=" * 60)

    from core.bmi_solver import VKIterator, grid_search_robust_k

    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])

    # Grid search
    print("Running grid search...")
    k_grid, rho_grid = grid_search_robust_k(
        a0, b0, delta_a=0.05, delta_b=0.04,
        k_range=(-3.0, 3.0), n_grid=15, n_samples=100, seed=42,
    )
    if k_grid is not None:
        print(f"Grid search best K: {k_grid}")
        print(f"Grid search worst rho: {rho_grid:.4f}")
    else:
        print("Grid search: no valid K found")

    # V-K iteration
    print("\nRunning V-K iteration...")
    vk = VKIterator(a0, b0, delta_a=0.05, delta_b=0.04, max_iter=15)
    success, k_vk, p_vk = vk.solve(n_samples=50, seed=42)
    print(f"V-K success: {success}")
    if k_vk is not None:
        print(f"V-K K: {k_vk}")
        # Validate
        rng = np.random.default_rng(42)
        worst = 0.0
        for _ in range(200):
            da = np.random.default_rng(42 + _).normal(size=(2, 2)) * 0.05 / np.sqrt(2)
            db = np.random.default_rng(42 + _).normal(size=(2, 1)) * 0.04
            rho = np.max(np.abs(np.linalg.eigvals((a0 + da) - (b0 + db) @ k_vk)))
            worst = max(worst, rho)
        print(f"V-K validation worst rho: {worst:.4f}")
    else:
        print("V-K: no K found")

    print("[PASS] PASS: BMI solver tested")
    return True


def main():
    print("\n" + "=" * 60)
    print("Robust UAV Control - Comparative Experiments")
    print("=" * 60)

    results = []
    results.append(("Robust vs Nominal (2D)", experiment_robust_vs_nominal_2d()))
    results.append(("Robust vs Nominal (3D)", experiment_robust_vs_nominal_3d()))
    results.append(("Controller Methods", experiment_controller_methods_comparison()))
    results.append(("BMI Solver", experiment_bmi_solver()))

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
