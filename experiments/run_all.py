"""Run all experiments and verifications."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from core.qmi import make_data, build_phi, build_n0, q0_from_n0
from core.lyapunov import (
    solve_discrete_lyapunov,
    check_stability,
    spectral_radius,
    compute_iss_parameters,
    simulate_iss_trajectory,
    min_eig,
    max_eig,
)
from core.s_procedure import build_m_constraints, find_sprocedure_tau, lifting, selection_matrices
from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback
from utils.visualization import plot_iss_convergence, plot_uav_trajectory, plot_uncertainty_ellipses
import matplotlib
matplotlib.use("Agg")


def experiment_1_nominal_stability():
    """Verify nominal stability of designed controller."""
    print("\n" + "=" * 60)
    print("Experiment 1: Nominal Stability")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()

    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="pole_placement")

    a_cl = a - b @ ctrl.k
    rho = spectral_radius(a_cl)

    print(f"Closed-loop spectral radius: {rho:.6f}")
    print(f"Controller K: {ctrl.k}")

    if check_stability(a_cl):
        print("[PASS] PASS: Nominal system is stable")
    else:
        print("[FAIL] FAIL: Nominal system is unstable")

    return rho < 1.0


def experiment_2_lyapunov():
    """Solve Lyapunov equation and verify positive definiteness."""
    print("\n" + "=" * 60)
    print("Experiment 2: Lyapunov Solution")
    print("=" * 60)

    a = np.array([[0.58, 0.10], [-0.04, 0.66]])
    b = np.array([[0.20], [0.12]])
    k = np.array([[0.8, -0.2]])

    a_cl = a - b @ k
    p = solve_discrete_lyapunov(a_cl, np.eye(2))

    print(f"Lyapunov matrix P:\n{p}")
    print(f"min_eig(P): {min_eig(p):.6f}")

    # Verify the equation
    residual = a_cl.T @ p @ a_cl - p + np.eye(2)
    err = np.linalg.norm(residual)
    print(f"||A_cl.T P A_cl - P + I||: {err:.2e}")

    if err < 1e-6 and min_eig(p) > 0:
        print("[PASS] PASS: Lyapunov equation solved correctly")
        return True
    else:
        print("[FAIL] FAIL: Lyapunov equation incorrect")
        return False


def experiment_3_iss_analysis():
    """Compute ISS parameters and simulate trajectory."""
    print("\n" + "=" * 60)
    print("Experiment 3: ISS Analysis")
    print("=" * 60)

    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])

    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a0, b0, method="pole_placement")
    k = ctrl.k

    alpha, beta, rho, gamma, lam_max, lam_min = compute_iss_parameters(
        a0, b0, k, delta_a=0.015, delta_b=0.015, n_samples=500, seed=42,
    )

    print(f"ISS Parameters:")
    print(f"  α = {alpha:.6f}")
    print(f"  β = {beta:.6f}")
    print(f"  ρ = {rho:.6f}")
    print(f"  γ = {gamma:.6f}")
    print(f"  λ_max = {lam_max:.6f}")
    print(f"  λ_min = {lam_min:.6f}")

    if alpha > 0:
        print("[PASS] PASS: ISS condition satisfied")

        x0 = np.array([1.0, -0.7])
        norms, bounds = simulate_iss_trajectory(
            a0, b0, k, 0.015, 0.015, x0, 0.006, 80,
            rho, gamma, lam_max, lam_min, seed=43,
        )

        print(f"  Final state norm: {norms[-1]:.6f}")
        print(f"  Final ISS bound:  {bounds[-1]:.6f}")

        if norms[-1] <= bounds[-1] + 1e-6:
            print("[PASS] PASS: Trajectory respects ISS bound")
            return True
    else:
        print("[FAIL] FAIL: ISS condition violated")
    return False


def experiment_4_uav_simulation():
    """Simulate UAV with robust controller."""
    print("\n" + "=" * 60)
    print("Experiment 4: UAV 2D Simulation")
    print("=" * 60)

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()

    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="pole_placement")

    x0 = np.array([2.0, -1.0, 0.0, 0.0])
    states, inputs = uav.simulate_trajectory(x0, ctrl, horizon=100, noise_std=0.02, seed=42)

    final_pos = states[:2, -1]
    print(f"Final position: ({final_pos[0]:.3f}, {final_pos[1]:.3f})")
    print(f"Max position error: {np.linalg.norm(states[:2, :], axis=0).max():.3f}")
    print("[PASS] PASS: UAV simulation completed")
    return True


def experiment_5_robust_stability_sampling():
    """Check robust stability via sampling."""
    print("\n" + "=" * 60)
    print("Experiment 5: Robust Stability (Sampling)")
    print("=" * 60)

    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])

    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a0, b0, method="pole_placement")

    is_stable, worst_rho = ctrl.check_robust_stability(
        a0, b0, delta_a=0.05, delta_b=0.04, n_samples=200, seed=42,
    )

    print(f"Worst-case spectral radius: {worst_rho:.6f}")
    if is_stable:
        print("[PASS] PASS: Robustly stable (all samples)")
    else:
        print("[FAIL] FAIL: Some samples are unstable")
    return is_stable


def experiment_6_s_procedure():
    """Test S-procedure for scalar example."""
    print("\n" + "=" * 60)
    print("Experiment 6: S-Procedure (Scalar)")
    print("=" * 60)

    from core.qmi import build_phi

    n, m, t = 1, 1, 3
    a0 = np.array([[0.5]])
    b0 = np.array([[1.0]])
    x_minus = np.array([[1.0, 0.2, -0.3]])
    u_minus = np.array([[0.0, 1.0, -0.5]])
    w = np.zeros((n, t))
    x_plus = a0 @ x_minus + b0 @ u_minus + w

    phi = build_phi(n, t, 1e-3)
    m0, m1, m2 = build_m_constraints(x_minus, x_plus, u_minus, phi, 0.02, 0.02)

    k = np.array([[0.4]])
    p = np.array([[1.0]])

    h_a, h_b = selection_matrices(n, m)
    g = h_a - k.T @ h_b
    d = 5
    ns = np.zeros((d, d))
    ns[0, 0] = -1.0
    ns += g.T @ p @ g

    ok, tau, best = find_sprocedure_tau(ns, [m0, m1, m2])
    print(f"Found tau: {tau}")
    print(f"Best max_eig: {best:.2e}")

    if ok:
        print("[PASS] PASS: S-procedure condition satisfied")
    else:
        print("[FAIL] FAIL: S-procedure condition not satisfied")
    return ok


def main():
    print("\n" + "=" * 60)
    print("Robust UAV Control - Experiment Suite")
    print("=" * 60)

    results = []
    results.append(("Nominal Stability", experiment_1_nominal_stability()))
    results.append(("Lyapunov", experiment_2_lyapunov()))
    results.append(("ISS Analysis", experiment_3_iss_analysis()))
    results.append(("UAV Simulation", experiment_4_uav_simulation()))
    results.append(("Robust Stability", experiment_5_robust_stability_sampling()))
    results.append(("S-Procedure", experiment_6_s_procedure()))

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

