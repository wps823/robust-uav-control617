"""Unit tests for core algorithms."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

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


class TestQMI:
    def test_build_phi_shape(self):
        phi = build_phi(2, 5, 0.1)
        assert phi.shape == (7, 7)

    def test_build_phi_values(self):
        phi = build_phi(2, 3, 0.5)
        assert np.allclose(phi[:2, :2], 0.25 * np.eye(2))
        assert np.allclose(phi[2:, 2:], -np.eye(3))

    def test_q0_from_n0(self):
        a = np.array([[0.5, 0.1], [0.0, 0.6]])
        b = np.array([[0.2], [0.1]])
        _, _, xm, xp, um, w = make_data(seed=1)
        phi = build_phi(2, xm.shape[1], 0.05)
        n0 = build_n0(xm, xp, um, phi)
        q0 = q0_from_n0(n0, a, b)
        assert q0.shape == (2, 2)


class TestLyapunov:
    def test_solve_discrete_lyapunov(self):
        a = np.array([[0.5, 0.1], [0.0, 0.3]])
        q = np.eye(2)
        p = solve_discrete_lyapunov(a, q)

        # Verify symmetry
        assert np.allclose(p, p.T, atol=TOL)

        # Verify equation
        residual = a.T @ p @ a - p + q
        assert np.linalg.norm(residual) < 1e-5

    def test_check_stability_stable(self):
        a = np.array([[0.5, 0.1], [0.0, 0.3]])
        assert check_stability(a)

    def test_check_stability_unstable(self):
        a = np.array([[1.5, 0.0], [0.0, 0.3]])
        assert not check_stability(a)

    def test_spectral_radius(self):
        a = np.array([[0.5, 0.0], [0.0, -0.3]])
        assert abs(spectral_radius(a) - 0.5) < TOL

    def test_min_max_eig(self):
        p = np.array([[2.0, 0.5], [0.5, 1.0]])
        assert min_eig(p) > 0
        assert max_eig(p) > min_eig(p)


class TestSProcedure:
    def test_build_m_constraints(self):
        _, _, xm, xp, um, w = make_data(seed=1)
        phi = build_phi(2, xm.shape[1], 0.05)
        m0, m1, m2 = build_m_constraints(xm, xp, um, phi, 0.1, 0.1)
        d = 3 * 2 + 2 * 1
        assert m0.shape == (d, d)
        assert m1.shape == (d, d)
        assert m2.shape == (d, d)

    def test_lifting(self):
        a0 = np.eye(2)
        b0 = np.zeros((2, 1))
        da = np.zeros((2, 2))
        db = np.zeros((2, 1))
        psi = lifting(a0, b0, da, db)
        assert psi.shape[0] == 2
        assert psi.shape[1] == 2

    def test_selection_matrices(self):
        h_a, h_b = selection_matrices(2, 1)
        d = 3 * 2 + 2 * 1
        assert h_a.shape == (2, d)
        assert h_b.shape == (1, d)


class TestUAV:
    def test_uav_nominal_dimensions(self):
        uav = UAV2D(dt=0.1, mass=1.0)
        a, b = uav.get_nominal()
        assert a.shape == (4, 4)
        assert b.shape == (4, 2)

    def test_uav_step(self):
        uav = UAV2D(dt=0.1, mass=1.0)
        x = np.array([1.0, 2.0, 0.5, -0.3])
        u = np.array([0.1, -0.1])
        x_next = uav.step(x, u)
        assert x_next.shape == (4,)

    def test_uav_simulation(self):
        uav = UAV2D(dt=0.1, mass=1.0)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b)
        x0 = np.zeros(4)
        states, inputs = uav.simulate_trajectory(x0, ctrl, horizon=50, noise_std=0.0, seed=1)
        assert states.shape == (4, 51)
        assert inputs.shape == (2, 50)


class TestController:
    def test_design_controller(self):
        a = np.array([[0.5, 0.1], [0.0, 0.3]])
        b = np.array([[0.2], [0.1]])
        ctrl = RobustStateFeedback()
        k = ctrl.design_from_nominal(a, b, method="pole_placement")
        assert k.shape == (1, 2)

    def test_control_input(self):
        a = np.array([[0.5, 0.1], [0.0, 0.3]])
        b = np.array([[0.2], [0.1]])
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method="pole_placement")
        x = np.array([1.0, -0.5])
        u = ctrl.control(x)
        assert u.shape == (2,)

    def test_check_robust_stability(self):
        a = np.array([[0.5, 0.1], [0.0, 0.3]])
        b = np.array([[0.2], [0.1]])
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method="pole_placement")
        is_stable, worst_rho = ctrl.check_robust_stability(a, b, 0.01, 0.01, n_samples=50)
        assert isinstance(is_stable, bool)
        assert worst_rho >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
