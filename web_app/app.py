"""Interactive Streamlit Web App for Robust UAV Control."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import base64
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback
from core.lyapunov import compute_iss_parameters, simulate_iss_trajectory
from core.qmi import make_data
from models.uav_3d import UAV3D, TrajectoryTracker
from controllers.trajectory_controller import TrajectoryTrackingController, ComparativeController
from core.bmi_solver import VKIterator, grid_search_robust_k
from utils.disturbance_analysis import DisturbanceInjector, ParameterSweep
from utils.animation import UAVAnimator
from utils.visualization import (
    plot_iss_convergence,
    plot_uav_trajectory,
    plot_uncertainty_ellipses,
    plot_phase_portrait,
    fig_to_base64,
)
st.set_page_config(
    page_title="Robust UAV Control Lab",
    page_icon=":helicopter:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main-title {
    font-size: 2.8rem; font-weight: 800;
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 50%, #a855f7 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem; letter-spacing: -0.03em;
}
.main-subtitle { font-size: 1.05rem; color: #64748b; margin-bottom: 2rem; font-weight: 400; }
.section-header {
    font-size: 1.6rem; font-weight: 700; color: #1e293b;
    margin-top: 1rem; margin-bottom: 0.6rem;
    padding-bottom: 0.4rem; border-bottom: 2px solid #e2e8f0;
}
.section-desc { color: #64748b; font-size: 0.95rem; margin-bottom: 1.2rem; }
.metric-card {
    background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
    border: 1px solid #e2e8f0; border-radius: 12px;
    padding: 1rem; text-align: center;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.metric-card:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(0,0,0,0.06); }
.metric-label { font-size: 0.75rem; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.3rem; }
.metric-value { font-size: 1.5rem; font-weight: 700; color: #1e293b; }
.status-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
.status-ok { background-color: #22c55e; box-shadow: 0 0 6px rgba(34,197,94,0.5); }
.status-warn { background-color: #f59e0b; box-shadow: 0 0 6px rgba(245,158,11,0.5); }
.status-bad { background-color: #ef4444; box-shadow: 0 0 6px rgba(239,68,68,0.5); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
[data-testid="stSidebar"] label { color: #cbd5e1 !important; font-weight: 500 !important; }
.stButton>button {
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%);
    color: white; border: none; border-radius: 8px;
    padding: 0.5rem 1.2rem; font-weight: 600;
    transition: all 0.2s ease;
}
.stButton>button:hover { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(99,102,241,0.35); filter: brightness(1.08); }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="main-title">Robust UAV Control Lab</div>', unsafe_allow_html=True)
st.markdown('<div class="main-subtitle">Interactive exploration of data-driven robust control using QMI / BMI / LMI techniques</div>', unsafe_allow_html=True)
st.sidebar.markdown('<h2 style="color:#f8fafc;margin-bottom:0.5rem;">Navigation</h2>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "ISS Analysis",
        "UAV Simulation",
        "3D Trajectory",
        "Pole Uncertainty",
        "Phase Portrait",
        "Controller Comparison",
        "Disturbance Analysis",
        "Parameter Sweep",
        "BMI Solver",
        "Animation",
    ],
    label_visibility="collapsed",
)
st.sidebar.markdown("<hr style='border-color:#334155;margin:1.2rem 0;'>", unsafe_allow_html=True)
st.sidebar.markdown('<h3 style="color:#f8fafc;">System Parameters</h3>', unsafe_allow_html=True)
dt = st.sidebar.slider("Sampling time dt [s]", 0.01, 0.5, 0.1, 0.01)
mass = st.sidebar.slider("UAV mass [kg]", 0.5, 5.0, 1.0, 0.1)
st.sidebar.markdown("<hr style='border-color:#334155;margin:1.2rem 0;'>", unsafe_allow_html=True)
st.sidebar.markdown('<h3 style="color:#f8fafc;">Uncertainty &amp; Noise</h3>', unsafe_allow_html=True)
eps = st.sidebar.slider("Noise bound epsilon", 0.001, 0.5, 0.05, 0.001)
delta_a = st.sidebar.slider("Delta A bound", 0.001, 0.5, 0.05, 0.001)
delta_b = st.sidebar.slider("Delta B bound", 0.001, 0.5, 0.04, 0.001)
st.sidebar.markdown("<hr style='border-color:#334155;margin:1.2rem 0;'>", unsafe_allow_html=True)
st.sidebar.markdown('<h3 style="color:#f8fafc;">Controller Design</h3>', unsafe_allow_html=True)
controller_method = st.sidebar.selectbox("Design method", ["pole_placement", "lqr"])
st.sidebar.markdown("<hr style='border-color:#334155;margin:1.2rem 0;'>", unsafe_allow_html=True)
seed = st.sidebar.number_input("Random seed", 1, 1000, 42)
def metric_row(cols, labels, values):
    for col, label, value in zip(cols, labels, values):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
def status_badge(ok, text_ok="Stable", text_bad="Unstable"):
    if ok:
        return f'<span class="status-dot status-ok"></span><span style="color:#16a34a;font-weight:600;">{text_ok}</span>'
    return f'<span class="status-dot status-bad"></span><span style="color:#dc2626;font-weight:600;">{text_bad}</span>'
if page == "Home":
    st.markdown('<div class="section-header">Welcome</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Overview of the data-driven robust control framework for UAVs.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### About This Project
        This interactive lab implements **data-driven robust control** algorithms for UAVs
        based on QMI (Quadratic Matrix Inequality), BMI (Bilinear Matrix Inequality),
        and LMI/SDP (Linear Matrix Inequality / Semidefinite Programming) techniques.
        #### Key Features
        - **Data-driven system identification** with bounded noise
        - **Robust controller design** via S-procedure
        - **ISS (Input-to-State Stability) analysis** with guaranteed bounds
        - **Real-time simulation** with parameter sweeps
        - **Visual pole uncertainty** analysis
        - **Trajectory tracking** in 2D and 3D
        - **Controller comparison** (robust vs nominal)
        - **Disturbance rejection** analysis
        - **BMI solver** with V-K iteration
        - **Animation generation** for presentations
        #### Mathematical Framework
        1. **System model**: x_{k+1} = A x_k + B u_k + w_k, ||w_k|| <= epsilon
        2. **Uncertainty**: A in B(A_nom, delta_A), B in B(B_nom, delta_B)
        3. **Controller**: u = -K x
        4. **Stability**: Lyapunov + S-procedure guarantees
        """)
    with col2:
        st.info("""
        **Quick Start:**
        1. Adjust parameters in the sidebar
        2. Navigate through the tabs above
        3. Observe real-time updates
        """)
        uav = UAV2D(dt=dt, mass=mass)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method=controller_method)
        a_cl = a - b @ ctrl.k
        rho = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
        stable = rho < 1.0
        st.markdown(f"**Nominal spectral radius:** {rho:.4f}", unsafe_allow_html=True)
        st.markdown(status_badge(stable, "Nominal system stable", "Nominal system unstable"), unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        metric_row([c1, c2], ["State dim", "Input dim"], [str(a.shape[0]), str(b.shape[1])])
elif page == "ISS Analysis":
    st.markdown('<div class="section-header">Input-to-State Stability (ISS) Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Analyze robust stability bounds for uncertain systems with bounded noise.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Settings")
        horizon = st.slider("Horizon", 10, 200, 80, 5)
        w_sup = st.slider("Noise sup bound", 0.001, 0.5, 0.02, 0.001)
        n_samples = st.slider("Sample count", 100, 1000, 500, 50)
        a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
        b0 = np.array([[0.18], [0.12]])
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a0, b0, method=controller_method)
        k = ctrl.k
        x0 = np.array([1.0, -0.7])
        with st.spinner("Computing ISS parameters..."):
            alpha, beta, rho, gamma, lam_max, lam_min = compute_iss_parameters(
                a0, b0, k, delta_a, delta_b, n_samples=n_samples, seed=seed
            )
        st.markdown("<hr>", unsafe_allow_html=True)
        st.subheader("ISS Parameters")
        c1, c2, c3, c4 = st.columns(4)
        metric_row([c1, c2, c3, c4],
            ["alpha", "beta", "rho", "gamma"],
            [f"{alpha:.4f}", f"{beta:.4f}", f"{rho:.4f}", f"{gamma:.4f}"])
        iss_ok = alpha > 0
        st.markdown(status_badge(iss_ok, "ISS satisfied (alpha > 0)", "ISS violated (alpha <= 0)"), unsafe_allow_html=True)
    with col2:
        with st.spinner("Simulating trajectory..."):
            norms, bounds = simulate_iss_trajectory(
                a0, b0, k, delta_a, delta_b, x0, w_sup, horizon,
                rho, gamma, lam_max, lam_min, seed=seed + 1,
            )
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=norms, mode='lines', name='State norm ||x(t)||',
            line=dict(color='#0ea5e9', width=2.5),
        ))
        fig.add_trace(go.Scatter(
            y=bounds, mode='lines', name='ISS upper bound',
            line=dict(color='#ef4444', width=2.5, dash='dash'),
        ))
        fig.update_layout(
            title="Convergence: Sampled Trajectory vs ISS Bound",
            xaxis_title="Time step", yaxis_title="Norm",
            template="plotly_white", height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)
        final_norm = norms[-1]
        final_bound = bounds[-1]
        respect = final_norm <= final_bound + 1e-6
        st.markdown(status_badge(respect,
            f"Trajectory respects ISS bound at t={horizon}",
            f"Trajectory violates ISS bound at t={horizon}"), unsafe_allow_html=True)
elif page == "UAV Simulation":
    st.markdown('<div class="section-header">UAV 2D Trajectory Simulation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Simulate the 2D UAV with robust controller under noise.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Settings")
        sim_horizon = st.slider("Simulation steps", 20, 500, 100, 10)
        noise_std = st.slider("Noise std", 0.0, 0.2, 0.02, 0.001)
        x0_px = st.slider("Initial x [m]", -5.0, 5.0, 2.0, 0.1)
        x0_py = st.slider("Initial y [m]", -5.0, 5.0, -1.0, 0.1)
        target_x = st.slider("Target x [m]", -5.0, 5.0, 0.0, 0.1)
        target_y = st.slider("Target y [m]", -5.0, 5.0, 0.0, 0.1)
        uav = UAV2D(dt=dt, mass=mass)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method=controller_method)
        is_stable, worst_rho = ctrl.check_robust_stability(a, b, delta_a, delta_b, seed=seed)
        st.markdown("<hr>", unsafe_allow_html=True)
        st.subheader("Controller Info")
        c1, c2 = st.columns(2)
        metric_row([c1, c2],
            ["Gain norm", "Worst-case rho"],
            [f"{np.linalg.norm(ctrl.k):.4f}", f"{worst_rho:.4f}"])
        st.markdown(status_badge(is_stable, "Robustly stable (sampled)", "Unstable for some samples"), unsafe_allow_html=True)
    with col2:
        with st.spinner("Running simulation..."):
            x0 = np.array([x0_px, x0_py, 0.0, 0.0])
            target = np.array([target_x, target_y])
            states, inputs = uav.simulate_trajectory(
                x0, ctrl, horizon=sim_horizon, noise_std=noise_std, seed=seed,
            )
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=states[0, :], y=states[1, :],
            mode='lines+markers', name='Trajectory',
            line=dict(color='#0ea5e9', width=2.5),
            marker=dict(size=4, color=np.arange(states.shape[1]), colorscale='Viridis'),
        ))
        fig1.add_trace(go.Scatter(
            x=[x0_px], y=[x0_py], mode='markers', name='Start',
            marker=dict(size=14, color='#22c55e', symbol='circle'),
        ))
        fig1.add_trace(go.Scatter(
            x=[target_x], y=[target_y], mode='markers', name='Target',
            marker=dict(size=18, color='#f59e0b', symbol='star'),
        ))
        fig1.update_layout(
            title="UAV Position Trajectory",
            xaxis_title="x [m]", yaxis_title="y [m]",
            template="plotly_white", height=500,
            yaxis=dict(scaleanchor="x", scaleratio=1),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig1, use_container_width=True)
        fig2 = make_subplots(rows=2, cols=1, subplot_titles=("Position", "Velocity"))
        t = np.arange(sim_horizon + 1)
        fig2.add_trace(go.Scatter(x=t, y=states[0, :], name="px", line=dict(color='#0ea5e9')), row=1, col=1)
        fig2.add_trace(go.Scatter(x=t, y=states[1, :], name="py", line=dict(color='#6366f1')), row=1, col=1)
        fig2.add_trace(go.Scatter(x=t, y=states[2, :], name="vx", line=dict(color='#22c55e')), row=2, col=1)
        fig2.add_trace(go.Scatter(x=t, y=states[3, :], name="vy", line=dict(color='#ef4444')), row=2, col=1)
        fig2.update_layout(height=500, template="plotly_white", showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig2, use_container_width=True)

elif page == "Pole Uncertainty":
    st.markdown('<div class=\"section-header\">Closed-Loop Pole Uncertainty</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Visualize how parameter uncertainty affects closed-loop poles.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        n_samples = st.slider("Sample count", 50, 500, 150, 10)
        uav = UAV2D(dt=dt, mass=mass)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method=controller_method)
        poles_nom = np.linalg.eigvals(a - b @ ctrl.k)
        st.subheader("Nominal Poles")
        for i, p in enumerate(poles_nom):
            st.write(f"  Pole {i+1} = {p:.4f}")
    with col2:
        fig = plot_uncertainty_ellipses(a, b, ctrl.k, delta_a, delta_b, n_samples=n_samples, seed=seed)
        st.image(fig_to_base64(fig), use_column_width=True)

elif page == "Phase Portrait":
    st.markdown('<div class=\"section-header\">Phase Portrait</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Vector field visualization of the closed-loop dynamics.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        xlim = st.slider("x-axis range", -3.0, 3.0, (-2.0, 2.0), 0.1)
        ylim = st.slider("y-axis range", -3.0, 3.0, (-2.0, 2.0), 0.1)
        grid = st.slider("Grid density", 10, 40, 20, 2)
        uav = UAV2D(dt=dt, mass=mass)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method=controller_method)
    with col2:
        fig = plot_phase_portrait(a, b, ctrl.k, xlim=xlim, ylim=ylim, grid_points=grid)
        st.image(fig_to_base64(fig), use_column_width=True)

elif page == "3D Trajectory":
    st.markdown('<div class=\"section-header\">3D Trajectory Tracking</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Track a reference trajectory in 3D space with feedforward compensation.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        traj_type = st.selectbox("Trajectory type", ["circle", "lemniscate", "helix"])
        sim_horizon = st.slider("Horizon (steps)", 50, 500, 200, 10)
        noise_std = st.slider("Noise std", 0.0, 0.2, 0.03, 0.005)
        mass_3d = st.slider("UAV mass [kg]", 0.5, 3.0, 1.5, 0.1)
        uav3d = UAV3D(dt=0.05, mass=mass_3d)
        a, b = uav3d.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method="lqr")
        tracker = TrajectoryTracker(traj_type=traj_type)
        tctrl = TrajectoryTrackingController(ctrl.k, tracker, dt=0.05)
    with col2:
        with st.spinner("Simulating 3D trajectory..."):
            x0 = np.zeros(6)
            states = np.zeros((6, sim_horizon + 1))
            states[:, 0] = x0
            refs = tracker.get_full_ref(0.05, sim_horizon)
            rng = np.random.default_rng(seed)
            for k in range(sim_horizon):
                u = tctrl.control_with_feedforward(states[:, k], k * 0.05, mass_3d)
                w = rng.normal(size=6) * noise_std
                states[:, k + 1] = uav3d.step(states[:, k], u, w)
        fig3d = go.Figure(data=[
            go.Scatter3d(x=states[0,:], y=states[1,:], z=states[2,:], mode="lines+markers", name="Actual", line=dict(color="#0ea5e9", width=4), marker=dict(size=3, color=np.arange(sim_horizon+1), colorscale="Viridis")),
            go.Scatter3d(x=refs[0,:], y=refs[1,:], z=refs[2,:], mode="lines", name="Reference", line=dict(color="#ef4444", width=2, dash="dash")),
        ])
        fig3d.add_trace(go.Scatter3d(x=[x0[0]], y=[x0[1]], z=[x0[2]], mode="markers", name="Start", marker=dict(size=8, color="#22c55e")))
        fig3d.update_layout(title="3D Trajectory Tracking", scene=dict(xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]"), template="plotly_white", height=600, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig3d, use_container_width=True)
        pos_errors = np.linalg.norm(states[:3,:] - refs[:3,:], axis=0)
        fig_err = go.Figure()
        fig_err.add_trace(go.Scatter(y=pos_errors, mode="lines", name="Position error", line=dict(color="#ef4444", width=2)))
        fig_err.update_layout(title="Tracking Error", xaxis_title="Time step", yaxis_title="Error [m]", template="plotly_white", height=300, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_err, use_container_width=True)
        c1, c2 = st.columns(2)
        metric_row([c1, c2], ["Mean error", "Max error"], [f"{np.mean(pos_errors):.4f} m", f"{np.max(pos_errors):.4f} m"])

elif page == "Controller Comparison":
    st.markdown('<div class=\"section-header\">Controller Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Compare robust vs nominal controllers side-by-side.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        comp_horizon = st.slider("Horizon", 50, 300, 100, 10)
        comp_noise = st.slider("Noise std", 0.0, 0.2, 0.05, 0.005)
        init_x = st.slider("Initial x", -5.0, 5.0, 2.0, 0.1)
        init_y = st.slider("Initial y", -5.0, 5.0, -1.0, 0.1)
        uav = UAV2D(dt=0.1, mass=1.0)
        a, b = uav.get_nominal()
        robust_ctrl = RobustStateFeedback()
        robust_ctrl.design_from_nominal(a, b, method="lqr")
        nominal_ctrl = RobustStateFeedback()
        nominal_ctrl.design_from_nominal(a, b, method="pole_placement")
        comp = ComparativeController()
        metrics = comp.compare_controllers(uav, np.array([init_x, init_y, 0.0, 0.0]), robust_ctrl, nominal_ctrl, horizon=comp_horizon, noise_std=comp_noise, seed=seed)
    with col2:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Robust", "Nominal"))
        sr, sn = metrics["states_robust"], metrics["states_nominal"]
        fig.add_trace(go.Scatter(x=sr[0,:], y=sr[1,:], mode="lines+markers", marker=dict(color=np.arange(sr.shape[1]), colorscale="Viridis", size=4), line=dict(color="#0ea5e9", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=sn[0,:], y=sn[1,:], mode="lines+markers", marker=dict(color=np.arange(sn.shape[1]), colorscale="Viridis", size=4), line=dict(color="#6366f1", width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=[init_x], y=[init_y], mode="markers", marker=dict(size=12, color="#22c55e")), row=1, col=1)
        fig.add_trace(go.Scatter(x=[init_x], y=[init_y], mode="markers", marker=dict(size=12, color="#22c55e")), row=1, col=2)
        fig.update_layout(height=500, template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        data = {"Metric": ["Max Error", "Mean Error", "SS Error", "Settling Time", "Control Effort"], "Robust": [f"{metrics['robust']['max_error']:.4f}", f"{metrics['robust']['mean_error']:.4f}", f"{metrics['robust']['ss_error']:.4f}", f"{metrics['robust']['settling_time']}", f"{metrics['robust']['control_effort']:.2f}"], "Nominal": [f"{metrics['nominal']['max_error']:.4f}", f"{metrics['nominal']['mean_error']:.4f}", f"{metrics['nominal']['ss_error']:.4f}", f"{metrics['nominal']['settling_time']}", f"{metrics['nominal']['control_effort']:.2f}"]}
        st.table(pd.DataFrame(data))

elif page == "Disturbance Analysis":
    st.markdown('<div class=\"section-header\">Disturbance Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Analyze UAV response to various disturbance types.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        dist_type = st.selectbox("Disturbance type", ["impulse", "step", "wind_gust", "sinusoidal"])
        dist_horizon = st.slider("Horizon", 50, 300, 150, 10)
        dist_time = st.slider("Disturbance start", 0, dist_horizon - 20, 30)
        dist_mag = st.slider("Magnitude", 0.1, 3.0, 1.0, 0.1)
        uav = UAV2D(dt=0.1, mass=1.0)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method="lqr")
        states = np.zeros((4, dist_horizon + 1))
        states[:,0] = np.zeros(4)
        for k in range(dist_horizon):
            u = ctrl.control(states[:,k])
            w = np.zeros(4)
            if dist_type == "impulse" and k == dist_time:
                w[2:] = dist_mag
            elif dist_type == "step" and k >= dist_time:
                w[2:] = dist_mag * 0.5
            elif dist_type == "wind_gust" and dist_time <= k < dist_time + 50:
                w[2] = dist_mag
            elif dist_type == "sinusoidal" and k >= dist_time:
                w[2] = dist_mag * np.sin(0.1 * (k - dist_time))
            states[:,k+1] = uav.step(states[:,k], u, w)
    with col2:
        pos_norms = np.linalg.norm(states[:2,:], axis=0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=pos_norms, mode="lines", name="Position norm", line=dict(color="#0ea5e9", width=2)))
        fig.add_vline(x=dist_time, line_dash="dash", line_color="#ef4444", annotation_text="disturbance start")
        fig.update_layout(title=f"Response to {dist_type}", xaxis_title="Time step", yaxis_title="Position norm [m]", template="plotly_white", height=450, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True)
        c1, c2 = st.columns(2)
        metric_row([c1, c2], ["Max deviation", "Steady-state error"], [f"{np.max(pos_norms):.4f} m", f"{np.mean(pos_norms[-20:]):.4f} m"])

elif page == "Parameter Sweep":
    st.markdown('<div class=\"section-header\">Parameter Sweep</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Sweep uncertainty radius or noise level to analyze stability margins.</div>', unsafe_allow_html=True)
    sweep_type = st.selectbox("Sweep type", ["uncertainty_radius", "noise_level"])
    if sweep_type == "uncertainty_radius":
        delta_min = st.slider("Min delta", 0.0, 0.3, 0.0, 0.01)
        delta_max = st.slider("Max delta", 0.0, 0.5, 0.3, 0.01)
        n_points = st.slider("Grid points", 5, 30, 15)
        n_samples = st.slider("Samples per point", 50, 500, 200)
        a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
        b0 = np.array([[0.18], [0.12]])
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a0, b0, method="pole_placement")
        delta_range = np.linspace(delta_min, delta_max, n_points)
        with st.spinner("Running sweep..."):
            deltas, worst_rhos, stable_fracs = ParameterSweep.sweep_uncertainty(a0, b0, ctrl.k, delta_range, n_samples=n_samples, seed=seed)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=deltas, y=worst_rhos, mode="lines+markers", name="Worst spectral radius", line=dict(color="#0ea5e9")), secondary_y=False)
        fig.add_trace(go.Scatter(x=deltas, y=stable_fracs*100, mode="lines+markers", name="Stable fraction (%)", line=dict(color="#22c55e")), secondary_y=True)
        fig.add_hline(y=1.0, line_dash="dash", line_color="#ef4444", secondary_y=False)
        fig.update_layout(title="Uncertainty Radius Sweep", template="plotly_white", height=450, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        fig.update_xaxes(title_text="Delta")
        fig.update_yaxes(title_text="Spectral radius", secondary_y=False)
        fig.update_yaxes(title_text="Stable %", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)
        margin_idx = np.where(worst_rhos < 1.0)[0]
        if len(margin_idx) > 0:
            st.markdown(status_badge(True, f"Robust stability margin: delta <= {deltas[margin_idx[-1]]:.3f}", ""), unsafe_allow_html=True)
        else:
            st.markdown(status_badge(False, "", "No robust stability margin found"), unsafe_allow_html=True)
    elif sweep_type == "noise_level":
        noise_min = st.slider("Min noise", 0.0, 0.1, 0.0, 0.005)
        noise_max = st.slider("Max noise", 0.0, 0.3, 0.2, 0.01)
        n_points = st.slider("Grid points", 5, 20, 10)
        uav = UAV2D(dt=0.1, mass=1.0)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method="lqr")
        noise_range = np.linspace(noise_min, noise_max, n_points)
        with st.spinner("Running sweep..."):
            noises, mean_errs, max_errs = ParameterSweep.sweep_noise_level(uav, ctrl, noise_range, horizon=80, n_trials=10, seed=seed)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=noises, y=mean_errs, mode="lines+markers", name="Mean error", line=dict(color="#0ea5e9")))
        fig.add_trace(go.Scatter(x=noises, y=max_errs, mode="lines+markers", name="Max error", line=dict(color="#ef4444")))
        fig.update_layout(title="Noise Level Sweep", xaxis_title="Noise std", yaxis_title="Error [m]", template="plotly_white", height=450, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True)

elif page == "BMI Solver":
    st.markdown('<div class=\"section-header\">BMI Solver (V-K Iteration)</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Solve the bilinear matrix inequality via alternating V-K iteration.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        bmi_delta_a = st.slider("Delta A", 0.001, 0.2, 0.05, 0.001)
        bmi_delta_b = st.slider("Delta B", 0.001, 0.2, 0.04, 0.001)
        max_iter = st.slider("Max iterations", 5, 50, 20)
        n_samples_vk = st.slider("Samples per iter", 20, 200, 50)
        a0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
        b0 = np.array([[0.18], [0.12]])
        if st.button("Run V-K Iteration"):
            with st.spinner("Running V-K iteration..."):
                vk = VKIterator(a0, b0, delta_a=bmi_delta_a, delta_b=bmi_delta_b, max_iter=max_iter)
                success, k_vk, p_vk = vk.solve(n_samples=n_samples_vk, seed=seed)
            st.subheader("Results")
            st.write(f"Success: {success}")
            if k_vk is not None:
                st.write(f"K = {k_vk}")
                rng = np.random.default_rng(seed)
                worst = 0.0
                for _ in range(200):
                    da = rng.normal(size=(2,2)) * bmi_delta_a / np.sqrt(2)
                    db = rng.normal(size=(2,1)) * bmi_delta_b
                    rho = np.max(np.abs(np.linalg.eigvals((a0+da)-(b0+db)@k_vk)))
                    worst = max(worst, rho)
                st.metric("Validation worst rho", f"{worst:.4f}")
                if worst < 1.0:
                    st.markdown(status_badge(True, "Validated: robustly stable", ""), unsafe_allow_html=True)
                else:
                    st.markdown(status_badge(False, "", "Some samples unstable"), unsafe_allow_html=True)
            if len(vk.history) > 0:
                fig = go.Figure()
                iters = [h["iter"] for h in vk.history]
                diffs = [h["k_diff"] for h in vk.history]
                fig.add_trace(go.Scatter(x=iters, y=diffs, mode="lines+markers", name="K diff", line=dict(color="#0ea5e9")))
                fig.update_layout(title="V-K Convergence", xaxis_title="Iteration", yaxis_title="K_new - K norm", template="plotly_white", yaxis_type="log", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Grid Search")
        if st.button("Run Grid Search"):
            with st.spinner("Running grid search..."):
                k_grid, rho_grid = grid_search_robust_k(a0, b0, delta_a=bmi_delta_a, delta_b=bmi_delta_b, k_range=(-3.0, 3.0), n_grid=15, n_samples=100, seed=seed)
            if k_grid is not None:
                st.write(f"Best K: {k_grid}")
                st.metric("Worst rho", f"{rho_grid:.4f}")
            else:
                st.markdown(status_badge(False, "", "No valid K found"), unsafe_allow_html=True)

elif page == "Animation":
    st.markdown('<div class=\"section-header\">Animation Generator</div>', unsafe_allow_html=True)
    st.markdown('<div class=\"section-desc\">Generate animated GIFs of UAV trajectories for presentations.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        anim_type = st.selectbox("Animation type", ["2D trajectory", "3D trajectory", "Comparison"])
        anim_horizon = st.slider("Horizon", 50, 300, 100)
        anim_noise = st.slider("Noise", 0.0, 0.2, 0.03)
        uav = UAV2D(dt=0.1, mass=1.0)
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b, method="lqr")
        states = np.zeros((4, anim_horizon + 1))
        states[:,0] = np.array([2.0, -1.0, 0.0, 0.0])
        rng = np.random.default_rng(seed)
        for k in range(anim_horizon):
            u = ctrl.control(states[:,k])
            w = rng.normal(size=4) * anim_noise
            states[:,k+1] = uav.step(states[:,k], u, w)
    with col2:
        if st.button("Generate Animation"):
            with st.spinner("Generating animation..."):
                if anim_type == "2D trajectory":
                    img_str = UAVAnimator.create_2d_trajectory_animation(states, title="UAV 2D Trajectory")
                elif anim_type == "3D trajectory":
                    states_3d = np.zeros((6, anim_horizon + 1))
                    states_3d[0,:] = states[0,:]
                    states_3d[1,:] = states[1,:]
                    states_3d[2,:] = np.linspace(0, 2, anim_horizon + 1)
                    img_str = UAVAnimator.create_3d_trajectory_animation(states_3d, title="UAV 3D Trajectory")
                else:
                    ctrl_nom = RobustStateFeedback()
                    ctrl_nom.design_from_nominal(a, b, method="pole_placement")
                    states_nom = np.zeros((4, anim_horizon + 1))
                    states_nom[:,0] = states[:,0]
                    rng2 = np.random.default_rng(seed)
                    for k in range(anim_horizon):
                        u = ctrl_nom.control(states_nom[:,k])
                        w = rng2.normal(size=4) * anim_noise
                        states_nom[:,k+1] = uav.step(states_nom[:,k], u, w)
                    img_str = UAVAnimator.create_comparison_animation(states, states_nom)
            st.markdown(f'<img src="data:image/gif;base64,{img_str}" width="100%">', unsafe_allow_html=True)
            st.download_button("Download GIF", data=base64.b64decode(img_str), file_name="uav_animation.gif", mime="image/gif")

st.sidebar.caption("Built with Streamlit | Robust UAV Control v1.0.0")