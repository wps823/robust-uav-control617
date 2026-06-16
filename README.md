# Robust UAV Control

**Data-driven robust control for UAVs using QMI / BMI / LMI techniques.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This project implements and extends data-driven robust control algorithms for UAVs, featuring:

- **Quadratic Matrix Inequalities (QMI)** for data consistency
- **Bilinear Matrix Inequalities (BMI)** for robust synthesis via V-K iteration
- **Linear Matrix Inequalities (LMI) / Semidefinite Programming (SDP)** for convex relaxations
- **S-procedure** for robust stability certificates
- **Input-to-State Stability (ISS)** analysis with guaranteed bounds
- **Model Predictive Control (MPC)** with robustness constraints
- **3D Trajectory Tracking** (circle, figure-8, helix)
- **Reinforcement Learning Interface** with safety shielding
- **Interactive Web App** with real-time parameter tuning

## Quick Start

### Installation

```bash
git clone https://github.com/yourusername/robust-uav-control.git
cd robust-uav-control
pip install -r requirements.txt
```

### Interactive Web App

Launch the Streamlit dashboard:

```bash
streamlit run web_app/app.py
```

**Features:**
- Home / ISS Analysis / UAV Simulation / Pole Uncertainty / Phase Portrait
- **3D Trajectory Tracking** - circle, lemniscate, helix
- **Controller Comparison** - robust vs nominal side-by-side
- **Disturbance Analysis** - impulse, step, wind gust, sinusoidal
- **Parameter Sweep** - uncertainty radius and noise level
- **BMI Solver** - V-K iteration with convergence plots
- **Animation Generator** - 2D/3D trajectory GIFs

### Run Experiments

```bash
# Core verification (6 experiments)
python experiments/run_all.py

# Disturbance analysis (5 experiments)
python experiments/disturbance_experiments.py

# Comparative analysis (4 experiments)
python experiments/comparative_experiments.py

# Unit tests
python tests/test_core_standalone.py
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/demo.ipynb
```

### Docker

```bash
docker-compose up
```

## Project Structure

```
robust-uav-control/
├── src/
│   ├── core/                  # Core algorithms
│   │   ├── qmi.py             # Quadratic Matrix Inequality utilities
│   │   ├── lmi.py             # LMI / SDP solvers
│   │   ├── lyapunov.py        # Lyapunov stability analysis
│   │   ├── s_procedure.py     # S-procedure for robust certificates
│   │   └── bmi_solver.py      # BMI V-K iteration solver
│   ├── models/
│   │   ├── uav_2d.py          # 2D UAV double-integrator model
│   │   └── uav_3d.py          # 3D quadrotor model + trajectory tracker
│   ├── controllers/
│   │   ├── robust_controller.py      # Robust state-feedback design
│   │   ├── trajectory_controller.py  # Trajectory tracking + comparison
│   │   └── mpc_controller.py         # Model Predictive Control
│   ├── utils/
│   │   ├── visualization.py          # Plotting utilities
│   │   ├── disturbance_analysis.py   # Disturbance injection + sweeps
│   │   ├── animation.py              # GIF animation generation
│   │   └── frequency_analysis.py     # Frequency domain analysis
│   ├── config/
│   │   └── settings.py               # Configuration management
│   └── rl_interface.py               # RL environment wrapper
├── web_app/
│   └── app.py                 # Interactive Streamlit application (11 pages)
├── experiments/
│   ├── run_all.py             # Core verification suite
│   ├── disturbance_experiments.py
│   └── comparative_experiments.py
├── notebooks/
│   └── demo.ipynb             # Interactive tutorial
├── tests/
│   ├── test_core.py           # pytest tests
│   └── test_core_standalone.py
├── .github/workflows/
│   └── ci.yml                 # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

## Mathematical Framework

### 1. System Model

Discrete-time linear system with bounded noise:

```
x_{k+1} = A x_k + B u_k + w_k,   ||w_k|| <= epsilon
```

### 2. Data-Driven Uncertainty Set

QMI set captures all (A, B) consistent with data:

```
Sigma_0 = {(A,B) : Q_0(A,B) >= 0}
```

### 3. Robust Controller Design

State-feedback `u = -K x` with S-procedure:

```
Find tau_i >= 0:  N_s + sum(tau_i * M_i) < 0
```

### 4. ISS Analysis

Guaranteed state bounds under bounded disturbances:

```
||x(t)|| <= sqrt(lambda_max(P)/lambda_min(P)) * (1-rho)^{t/2} ||x(0)|| + gamma * epsilon
```

### 5. BMI V-K Iteration

Iterative algorithm for BMI feasibility:
- Fix K, solve for P (convex LMI)
- Fix P, solve for K (convex LMI)
- Iterate until convergence

## Key Features

### 11 Interactive Pages

1. **Home** - Project overview and quick stats
2. **ISS Analysis** - Real-time ISS parameter computation and trajectory visualization
3. **UAV Simulation** - 2D trajectory with noise and target tracking
4. **Pole Uncertainty** - Sampled closed-loop pole visualization
5. **Phase Portrait** - Vector field of closed-loop dynamics
6. **3D Trajectory** - Circle, figure-8, and helix tracking in 3D
7. **Controller Comparison** - Robust vs nominal side-by-side metrics
8. **Disturbance Analysis** - Impulse, step, wind gust, sinusoidal injection
9. **Parameter Sweep** - Systematic uncertainty and noise sweeps
10. **BMI Solver** - V-K iteration with convergence history
11. **Animation** - Generate and download trajectory GIFs

### Experiments

| Experiment | Description |
|-----------|-------------|
| Nominal Stability | Verify closed-loop spectral radius < 1 |
| Lyapunov Solution | Solve discrete Lyapunov equation |
| ISS Analysis | Compute ISS params, validate trajectory bounds |
| UAV Simulation | 2D/3D trajectory under noise |
| Robust Stability | Sample-based stability verification |
| S-Procedure | Grid search for tau multipliers |
| Impulse Response | Recovery time after disturbance |
| Step Disturbance | Steady-state error analysis |
| Wind Gust | Constant disturbance for duration |
| Uncertainty Sweep | Stability margin vs delta |
| Noise Sweep | Error vs noise level |
| BMI V-K Iteration | Iterative BMI solver |
| Grid Search | Exhaustive K search for robust stability |
| Controller Comparison | Robust vs nominal metrics |

## References

Based on data-driven robust control theory using QMI, BMI, and SDP techniques for uncertain linear systems.

## License

MIT License - see [LICENSE](LICENSE).

## Contributing

Contributions welcome! Please open an issue or pull request.
