"""Performance benchmark suite."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import time
import numpy as np

from core.lyapunov import solve_discrete_lyapunov, compute_iss_parameters
from core.qmi import make_data, build_phi, build_n0
from core.s_procedure import build_m_constraints, find_sprocedure_tau
from core.bmi_solver import VKIterator, grid_search_robust_k
from models.uav_2d import UAV2D
from models.uav_3d import UAV3D
from controllers.robust_controller import RobustStateFeedback
from utils.data_loader import DataLoader, SystemIdentifier


def benchmark_lyapunov():
    a = np.array([[0.58, 0.10], [-0.04, 0.66]])
    q = np.eye(2)
    start = time.time()
    for _ in range(1000):
        p = solve_discrete_lyapunov(a, q)
    elapsed = time.time() - start
    print(f"  Lyapunov solve (1000x): {elapsed*1000:.1f} ms total, {elapsed:.3f} ms avg")
    return elapsed


def benchmark_iss():
    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a0, b0, method="pole_placement")
    k = ctrl.k
    start = time.time()
    compute_iss_parameters(a0, b0, k, 0.015, 0.015, n_samples=500, seed=42)
    elapsed = time.time() - start
    print(f"  ISS computation (500 samples): {elapsed*1000:.1f} ms")
    return elapsed


def benchmark_s_procedure():
    from core.s_procedure import selection_matrices
    a0 = np.array([[0.5]])
    b0 = np.array([[1.0]])
    x_minus = np.array([[1.0, 0.2, -0.3]])
    u_minus = np.array([[0.0, 1.0, -0.5]])
    w = np.zeros((1, 3))
    x_plus = a0 @ x_minus + b0 @ u_minus + w
    phi = build_phi(1, 3, 1e-3)
    m0, m1, m2 = build_m_constraints(x_minus, x_plus, u_minus, phi, 0.02, 0.02)
    k = np.array([[0.4]])
    p = np.array([[1.0]])
    h_a, h_b = selection_matrices(1, 1)
    g = h_a - k.T @ h_b
    ns = np.zeros((5, 5))
    ns[0, 0] = -1.0
    ns += g.T @ p @ g

    start = time.time()
    find_sprocedure_tau(ns, [m0, m1, m2], grid_points=30)
    elapsed = time.time() - start
    print(f"  S-procedure grid search (30 pts): {elapsed*1000:.1f} ms")
    return elapsed


def benchmark_vk_iteration():
    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])
    vk = VKIterator(a0, b0, delta_a=0.05, delta_b=0.04, max_iter=15)
    start = time.time()
    vk.solve(n_samples=50, seed=42)
    elapsed = time.time() - start
    print(f"  V-K iteration (15 iters, 50 samples): {elapsed*1000:.1f} ms")
    return elapsed


def benchmark_grid_search():
    a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    b0 = np.array([[0.18], [0.12]])
    start = time.time()
    grid_search_robust_k(a0, b0, 0.05, 0.04, (-3.0, 3.0), 15, 100, seed=42)
    elapsed = time.time() - start
    print(f"  Grid search (15x15, 100 samples): {elapsed*1000:.1f} ms")
    return elapsed


def benchmark_system_id():
    a_true, b_true, x_minus, x_plus, u_minus = DataLoader.generate_synthetic_dataset(
        n=4, m=2, t=500, noise_level=0.05, seed=42,
    )
    start = time.time()
    for _ in range(100):
        SystemIdentifier.least_squares(x_minus, x_plus, u_minus)
    elapsed = time.time() - start
    print(f"  System ID (100x, 500 samples): {elapsed*1000:.1f} ms total, {elapsed:.3f} ms avg")
    return elapsed


def benchmark_uav_simulation():
    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method="lqr")
    x0 = np.zeros(4)

    start = time.time()
    for _ in range(100):
        uav.simulate_trajectory(x0, ctrl, horizon=200, noise_std=0.02, seed=42)
    elapsed = time.time() - start
    print(f"  UAV sim (100x, 200 steps): {elapsed*1000:.1f} ms total, {elapsed:.3f} ms avg")
    return elapsed


def main():
    print("\n" + "=" * 60)
    print("Robust UAV Control - Performance Benchmarks")
    print("=" * 60)

    benchmarks = [
        ("Lyapunov", benchmark_lyapunov),
        ("ISS", benchmark_iss),
        ("S-Procedure", benchmark_s_procedure),
        ("V-K Iteration", benchmark_vk_iteration),
        ("Grid Search", benchmark_grid_search),
        ("System ID", benchmark_system_id),
        ("UAV Simulation", benchmark_uav_simulation),
    ]

    times = []
    for name, func in benchmarks:
        print(f"\n{name}:")
        t = func()
        times.append((name, t))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    total = sum(t for _, t in times)
    for name, t in times:
        pct = t / total * 100
        print(f"  {name:20} {t*1000:8.1f} ms  ({pct:5.1f}%)")
    print(f"\n  {'Total':20} {total*1000:8.1f} ms")


if __name__ == "__main__":
    main()
