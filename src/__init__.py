"""Robust UAV Control: Data-driven robust control library.

This package provides tools for robust controller design for UAVs
using QMI, BMI, LMI, and SDP techniques.

Modules:
    core: Core algorithms (QMI, LMI, Lyapunov, S-procedure, BMI solver)
    models: System models (2D UAV, 3D UAV, full quadrotor)
    controllers: Controller designs (robust, trajectory, MPC, adaptive)
    utils: Utilities (visualization, animation, analysis, data loading)
    config: Configuration management

Example:
    >>> from models.uav_2d import UAV2D
    >>> from controllers.robust_controller import RobustStateFeedback
    >>> uav = UAV2D()
    >>> a, b = uav.get_nominal()
    >>> ctrl = RobustStateFeedback()
    >>> ctrl.design_from_nominal(a, b)
"""

__version__ = "0.1.0"
__author__ = "Research Team"

from . import core
from . import models
from . import controllers
from . import utils
from . import config

__all__ = ["core", "models", "controllers", "utils", "config"]
