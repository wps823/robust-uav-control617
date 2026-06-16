# Changelog

## [0.1.0] - 2026-06-16

### Added
- Core QMI (Quadratic Matrix Inequality) utilities for data consistency
- LMI/SDP solvers for robust controller design
- Lyapunov stability analysis for discrete-time systems
- S-procedure for robust stability certificates
- BMI (Bilinear Matrix Inequality) solver via V-K iteration
- ISS (Input-to-State Stability) analysis with guaranteed bounds
- 2D UAV double-integrator model
- 3D quadrotor model with trajectory tracking
- Robust state-feedback controller design (pole placement, LQR)
- Trajectory tracking controller with feedforward
- Comparative controller analysis framework
- Model Predictive Control (MPC) with robustness constraints
- Adaptive control with recursive least squares (RLS)
- Gain-scheduled controller
- Disturbance injection (impulse, step, wind gust, sinusoidal)
- Parameter sweep analysis (uncertainty radius, noise level)
- Frequency domain analysis (Bode, Nyquist, robustness margin)
- System identification (least squares, regularized LS)
- Data loader for CSV and synthetic data generation
- Animation generator (2D/3D trajectory GIFs)
- Interactive Streamlit web app with 11 pages
- Jupyter notebook demo
- Docker and docker-compose support
- GitHub Actions CI pipeline
- Comprehensive test suite (24 tests)
- 15 verification experiments

### Features
- Real-time parameter tuning in Streamlit
- Side-by-side controller comparison
- 3D trajectory visualization (circle, lemniscate, helix)
- Convergence plots for ISS bounds
- Pole uncertainty visualization
- Phase portrait generation
- V-K iteration convergence history
- Robust stability margin analysis
- Noise sweep and sensitivity analysis
- Config management with dataclasses
- RL environment interface with safety shielding
