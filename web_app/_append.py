import base64
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from models.uav_2d import UAV2D
from controllers.robust_controller import RobustStateFeedback
from models.uav_3d import UAV3D, TrajectoryTracker
from controllers.trajectory_controller import TrajectoryTrackingController, ComparativeController
from core.bmi_solver import VKIterator, grid_search_robust_k
from utils.disturbance_analysis import DisturbanceInjector, ParameterSweep
from utils.animation import UAVAnimator
from utils.visualization import plot_uncertainty_ellipses, plot_phase_portrait, fig_to_base64

extra = """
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
"""
with open(r'C:\Users\wps\Desktop\LLL\robust-uav-control\web_app\app.py', 'a', encoding='utf-8') as f:
    f.write(extra)
print('Appended', extra.count(chr(10)), 'lines')
