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
