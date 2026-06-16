# API Reference

## Core Module

### `qmi.py`

- `build_phi(n, t, eps)` - Build noise characterization matrix
- `build_n0(x_minus, x_plus, u_minus, phi)` - Build data consistency matrix
- `q0_from_n0(n0, a, b)` - Extract Q0 from N0
- `make_data(seed, eps, n, m, t)` - Generate synthetic data

### `lyapunov.py`

- `solve_discrete_lyapunov(a, q)` - Solve A^T P A - P + Q = 0
- `check_stability(a)` - Check spectral radius < 1
- `compute_iss_parameters(a0, b0, k, delta_a, delta_b, n_samples, seed)` - Compute ISS bounds
- `simulate_iss_trajectory(...)` - Simulate with ISS bounds

### `s_procedure.py`

- `build_m_constraints(...)` - Build M-matrices
- `find_sprocedure_tau(ns, mats, grid_points)` - Grid search for tau
- `lifting(a0, b0, da, db)` - Build lifting matrix
- `selection_matrices(n, m)` - Build H_A, H_B

### `bmi_solver.py`

- `VKIterator` - V-K iteration class
- `grid_search_robust_k(...)` - Exhaustive K search

### `lmi.py`

- `solve_sdp_for_feedback(...)` - SDP for feedback design
- `solve_lyapunov_lmi(a_cl, q)` - Lyapunov LMI solver
- `check_stability_lmi(a, b, k)` - Stability check via LMI

## Models Module

### `uav_2d.py`

- `UAV2D(dt, mass)` - 2D double-integrator UAV
- Methods: `get_nominal()`, `generate_data(...)`, `step(...)`, `simulate_trajectory(...)`

### `uav_3d.py`

- `UAV3D(dt, mass)` - 3D quadrotor model
- `TrajectoryTracker(traj_type)` - Reference trajectory generator

### `full_quadrotor.py`

- `FullQuadrotor(dt, mass, arm_length)` - Full nonlinear quadrotor
- `get_nominal_linearization()` - Linearized dynamics
- `nonlinear_dynamics(x, u)` - Nonlinear dynamics
- `simulate_hover(controller, ...)` - Hover simulation

## Controllers Module

### `robust_controller.py`

- `RobustStateFeedback(k)` - State-feedback controller
- Methods: `design_from_nominal(...)`, `control(x)`, `check_robust_stability(...)`

### `trajectory_controller.py`

- `TrajectoryTrackingController(k_feedback, tracker, dt)` - Tracking with feedforward
- `ComparativeController()` - Compare multiple controllers

### `mpc_controller.py`

- `RobustMPC(a, b, horizon, q, r, state_bounds, input_bounds)` - MPC controller

### `adaptive_controller.py`

- `AdaptiveController(n, m, forgetting_factor, ...)` - RLS adaptive control
- `GainScheduledController(operating_points, gains)` - Gain scheduling

## Utils Module

### `visualization.py`

- `plot_iss_convergence(...)` - ISS convergence plot
- `plot_uav_trajectory(...)` - 2D trajectory plot
- `plot_uncertainty_ellipses(...)` - Pole uncertainty plot
- `plot_phase_portrait(...)` - Phase portrait

### `animation.py`

- `UAVAnimator.create_2d_trajectory_animation(...)` - 2D GIF
- `UAVAnimator.create_3d_trajectory_animation(...)` - 3D GIF
- `UAVAnimator.create_comparison_animation(...)` - Side-by-side GIF

### `disturbance_analysis.py`

- `DisturbanceInjector` - Various disturbance types
- `ParameterSweep` - Parameter sweep utilities

### `frequency_analysis.py`

- `compute_singular_values(...)` - Sensitivity singular values
- `compute_complementary_sensitivity(...)` - T(z) singular values
- `compute_robustness_margin(...)` - Gain and phase margins

### `advanced_viz.py`

- `plot_bode_magnitude(...)` - Bode magnitude plot
- `plot_nyquist(...)` - Nyquist plot
- `plot_lyapunov_level_sets(...)` - Lyapunov contours
- `plot_robustness_margin(...)` - Robustness margin plot
- `plot_cost_surface(...)` - Cost surface over K space

### `data_loader.py`

- `DataLoader.from_csv(...)` - Load from CSV
- `DataLoader.from_numpy(...)` - Preprocess numpy arrays
- `DataLoader.estimate_noise_bound(...)` - Estimate noise
- `DataLoader.generate_synthetic_dataset(...)` - Synthetic data
- `SystemIdentifier.least_squares(...)` - LS system ID
- `SystemIdentifier.regularized_least_squares(...)` - Ridge LS
