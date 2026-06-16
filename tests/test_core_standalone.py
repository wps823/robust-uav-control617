"""Unit tests for core algorithms (standalone, no pytest required)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

from core.qmi import build_phi, build_n0, q0_from_n0, make_data
from core.lyapunov import (
    solve_discrete_lyapunov,
    check_stability,
    spectral_radius,
    min_eig,
    max_eig,
)
from core.s_procedure import build_m_constraints, lifting, selection_matrices
from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback


TOL = 1e-6
passed = 0
failed = 0


def assert_true(name, condition):
    global passed, failed
    if condition:
        print(f"  [PASS] {name}")
        passed += 1
    else:
        print(f"  [FAIL] {name}")
        failed += 1


def test_qmi():
    print("\nTest QMI:")
    phi = build_phi(2, 5, 0.1)
    assert_true("phi shape", phi.shape == (7, 7))
    assert_true("phi values", np.allclose(phi[:2, :2], 0.01 * np.eye(2)) and np.allclose(phi[2:, 2:], -np.eye(5)))

    a = np.array([[0.5, 0.1], [0.0, 0.6]])
    b = np.array([[0.2], [0.1]])
    _, _, xm, xp, um, w = make_data(seed=1)
    phi = build_phi(2, xm.shape[1], 0.05)
    n0 = build_n0(xm, xp, um, phi)
    q0 = q0_from_n0(n0, a, b)
    assert_true("q0 shape", q0.shape == (2, 2))


def test_lyapunov():
    print("\nTest Lyapunov:")
    a = np.array([[0.5, 0.1], [0.0, 0.3]])
    q = np.eye(2)
    p = solve_discrete_lyapunov(a, q)
    assert_true("p symmetry", np.allclose(p, p.T, atol=TOL))

    residual = a.T @ p @ a - p + q
    assert_true("lyapunov equation", np.linalg.norm(residual) < 1e-5)

    assert_true("stable system", check_stability(a))
    assert_true("unstable system", not check_stability(np.array([[1.5, 0.0], [0.0, 0.3]])))

    assert_true("spectral radius", abs(spectral_radius(np.array([[0.5, 0.0], [0.0, -0.3]])) - 0.5) < TOL)

    p_test = np.array([[2.0, 0.5], [0.5, 1.0]])
    assert_true("min_eig positive", min_eig(p_test) > 0)
    assert_true("max_eig > min_eig", max_eig(p_test) > min_eig(p_test))


def test_s_procedure():
    print("\nTest S-Procedure:")
    _, _, xm, xp, um, w = make_data(seed=1)
    phi = build_phi(2, xm.shape[1], 0.05)
    m0, m1, m2 = build_m_constraints(xm, xp, um, phi, 0.1, 0.1)
    d = 3 * 2 + 2 * 1
    assert_true("m0 shape", m0.shape == (d, d))
    assert_true("m1 shape", m1.shape == (d, d))
    assert_true("m2 shape", m2.shape == (d, d))

    a0, b0 = np.eye(2), np.zeros((2, 1))
    psi = lifting(a0, b0, np.zeros((2, 2)), np.zeros((2, 1)))
    assert_true("lifting shape", psi.shape[1] == 2)

    h_a, h_b = selection_matrices(2, 1)
    assert_true("h_a shape", h_a.shape == (2, d))
    assert_true("h_b shape", h_b.shape == (1, d))


def test_uav():
    print("\nTest UAV:")
    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    assert_true("uav A shape", a.shape == (4, 4))
    assert_true("uav B shape", b.shape == (4, 2))

    x = np.array([1.0, 2.0, 0.5, -0.3])
    u = np.array([0.1, -0.1])
    x_next = uav.step(x, u)
    assert_true("uav step shape", x_next.shape == (4,))

    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b)
    x0 = np.zeros(4)
    states, inputs = uav.simulate_trajectory(x0, ctrl, horizon=50, noise_std=0.0, seed=1)
    assert_true("simulation states shape", states.shape == (4, 51))
    assert_true("simulation inputs shape", inputs.shape == (2, 50))


def test_controller():
    print("\nTest Controller:")
    a = np.array([[0.5, 0.1], [0.0, 0.3]])
    b = np.array([[0.2], [0.1]])
    ctrl = RobustStateFeedback()
    k = ctrl.design_from_nominal(a, b, method="pole_placement")
    assert_true("K shape", k.shape == (1, 2))

    x = np.array([1.0, -0.5])
    u = ctrl.control(x)
    assert_true("control shape", len(u.shape) >= 1)

    is_stable, worst_rho = ctrl.check_robust_stability(a, b, 0.01, 0.01, n_samples=50)
    assert_true("robust stability check", isinstance(is_stable, bool) and worst_rho >= 0)


def main():
    print("=" * 50)
    print("Running Core Tests")
    print("=" * 50)

    test_qmi()
    test_lyapunov()
    test_s_procedure()
    test_uav()
    test_controller()

    print("\n" + "=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50)
    return failed == 0


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)


