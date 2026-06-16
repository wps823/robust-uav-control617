# Getting Started

## Installation

```bash
git clone https://github.com/yourusername/robust-uav-control.git
cd robust-uav-control
pip install -r requirements.txt
```

## Quick Start

### 1. Basic UAV Simulation

```python
from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback

uav = UAV2D(dt=0.1, mass=1.0)
a, b = uav.get_nominal()

ctrl = RobustStateFeedback()
ctrl.design_from_nominal(a, b, method="lqr")

x0 = np.array([2.0, -1.0, 0.0, 0.0])
states, inputs = uav.simulate_trajectory(x0, ctrl, horizon=100)
```

### 2. ISS Analysis

```python
from core.lyapunov import compute_iss_parameters, simulate_iss_trajectory

alpha, beta, rho, gamma, lam_max, lam_min = compute_iss_parameters(
    a0, b0, k, delta_a=0.015, delta_b=0.015, n_samples=500)

norms, bounds = simulate_iss_trajectory(
    a0, b0, k, 0.015, 0.015, x0, w_sup, horizon, rho, gamma, lam_max, lam_min)
```

### 3. Interactive Web App

```bash
streamlit run web_app/app.py
```

### 4. Run Experiments

```bash
python experiments/run_all.py
python experiments/disturbance_experiments.py
python experiments/comparative_experiments.py
```

## Configuration

Edit `config_example.yaml` and load with:

```python
from config.settings import Config
config = Config.from_dict(yaml.safe_load(open("config.yaml")))
```
