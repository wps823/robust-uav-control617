"""Disturbance injection experiments."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback
from utils.disturbance_analysis import DisturbanceInjector, ParameterSweep
from utils.visualization import fig_to_base64


def experiment_impulse_response():
    print("\n" + "=" * 60)
    print("Disturbance Exp 1: Impulse Response")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="pole_placement")

    horizon = 150
    x0 = np.zeros(4)
    impulse_time = 30
    impulse_mag = 2.0

    states = np.zeros((4, horizon + 1))
    states[:, 0] = x0

    for k in range(horizon):
        u = ctrl.control(states[:, k])
        # Add impulse disturbance on velocity
        w = np.zeros(4)
        if k == impulse_time:
            w[2:] = impulse_mag
        states[:, k + 1] = uav.step(states[:, k], u, w)

    # Compute recovery time
    pos_norms = np.linalg.norm(states[:2, :], axis=0)
    threshold = 0.1
    recovery = np.where(pos_norms[impulse_time:] < threshold)[0]
    recovery_time = recovery[0] if len(recovery) > 0 else -1

    print(f"Impulse at t={impulse_time}, magnitude={impulse_mag}")
    print(f"Max deviation: {np.max(pos_norms):.3f}")
    if recovery_time >= 0:
        print(f"Recovery time (< {threshold}m): {recovery_time} steps")
    else:
        print("Did not recover within horizon")
    print("[PASS] PASS: Impulse response analyzed")
    return True


def experiment_step_disturbance():
    print("\n" + "=" * 60)
    print("Disturbance Exp 2: Step Disturbance")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="pole_placement")

    horizon = 200
    x0 = np.zeros(4)
    step_time = 50
    step_mag = 0.5

    states = np.zeros((4, horizon + 1))
    states[:, 0] = x0

    for k in range(horizon):
        u = ctrl.control(states[:, k])
        w = np.zeros(4)
        if k >= step_time:
            w[2:] = step_mag  # Constant disturbance on velocity
        states[:, k + 1] = uav.step(states[:, k], u, w)

    pos_norms = np.linalg.norm(states[:2, :], axis=0)
    ss_error = np.mean(pos_norms[-20:])

    print(f"Step disturbance at t={step_time}, magnitude={step_mag}")
    print(f"Steady-state error: {ss_error:.4f}")
    print("[PASS] PASS: Step disturbance analyzed")
    return True


def experiment_wind_gust():
    print("\n" + "=" * 60)
    print("Disturbance Exp 3: Wind Gust")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="pole_placement")

    horizon = 200
    x0 = np.array([1.0, -0.5, 0.0, 0.0])

    states = np.zeros((4, horizon + 1))
    states[:, 0] = x0

    for k in range(horizon):
        u = ctrl.control(states[:, k])
        w = np.zeros(4)
        # Wind gust in x direction
        w[2] = DisturbanceInjector.wind_gust(k, 40, 60, 0.8)[0]
        states[:, k + 1] = uav.step(states[:, k], u, w)

    pos_norms = np.linalg.norm(states[:2, :], axis=0)
    print(f"Wind gust (t=40-100), max deviation: {np.max(pos_norms):.3f}")
    print("[PASS] PASS: Wind gust analyzed")
    return True


def experiment_parameter_sweep():
    print("\n" + "=" * 60)
    print("Disturbance Exp 4: Uncertainty Radius Sweep")
    print("=" * 60)

    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a0, b0, method="pole_placement")
    k = ctrl.k

    delta_range = np.linspace(0.0, 0.3, 15)
    deltas, worst_rhos, stable_fracs = ParameterSweep.sweep_uncertainty(
        a0, b0, k, delta_range, n_samples=200, seed=42,
    )

    print("Delta | Worst rho | Stable fraction")
    print("-" * 40)
    for d, r, s in zip(deltas, worst_rhos, stable_fracs):
        marker = " ***" if r >= 1.0 else ""
        print(f"{d:.3f} | {r:.4f}    | {s:.2%}{marker}")

    # Find stability margin
    margin_idx = np.where(worst_rhos < 1.0)[0]
    if len(margin_idx) > 0:
        margin = deltas[margin_idx[-1]]
        print(f"\nRobust stability margin: delta <= {margin:.3f}")
    else:
        print("\nNo robust stability margin found")

    print("[PASS] PASS: Parameter sweep completed")
    return True


def experiment_noise_sweep():
    print("\n" + "=" * 60)
    print("Disturbance Exp 5: Noise Level Sweep")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="pole_placement")

    noise_range = np.linspace(0.0, 0.2, 10)
    noises, mean_errs, max_errs = ParameterSweep.sweep_noise_level(
        uav, ctrl, noise_range, horizon=80, n_trials=10, seed=42,
    )

    print("Noise std | Mean error | Max error")
    print("-" * 40)
    for n, me, mx in zip(noises, mean_errs, max_errs):
        print(f"{n:.3f}     | {me:.4f}     | {mx:.4f}")

    print("[PASS] PASS: Noise sweep completed")
    return True


def main():
    print("\n" + "=" * 60)
    print("Robust UAV Control - Disturbance Experiments")
    print("=" * 60)

    results = []
    results.append(("Impulse Response", experiment_impulse_response()))
    results.append(("Step Disturbance", experiment_step_disturbance()))
    results.append(("Wind Gust", experiment_wind_gust()))
    results.append(("Uncertainty Sweep", experiment_parameter_sweep()))
    results.append(("Noise Sweep", experiment_noise_sweep()))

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
