"""
Example 3: 3D Trajectory Tracking

Demonstrates 3D UAV trajectory tracking with different reference trajectories.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from models.uav_3d import UAV3D, TrajectoryTracker
from controllers.robust_controller import RobustStateFeedback
from controllers.trajectory_controller import TrajectoryTrackingController


def main():
    uav3d = UAV3D(dt=0.05, mass=1.5)
    A, B = uav3d.get_nominal()

    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(A, B, method="lqr")

    for traj_type in ["circle", "lemniscate", "helix"]:
        tracker = TrajectoryTracker(traj_type=traj_type)
        tctrl = TrajectoryTrackingController(ctrl.k, tracker, dt=0.05)

        x0 = np.zeros(6)
        states = np.zeros((6, 201))
        states[:, 0] = x0
        refs = tracker.get_full_ref(0.05, 200)

        rng = np.random.default_rng(42)
        for k in range(200):
            u = tctrl.control_with_feedforward(states[:, k], k * 0.05, 1.5)
            w = rng.normal(size=6) * 0.03
            states[:, k + 1] = uav3d.step(states[:, k], u, w)

        pos_errors = np.linalg.norm(states[:3, :] - refs[:3, :], axis=0)
        print(f"Trajectory: {traj_type:12} | Mean error: {np.mean(pos_errors):.4f}m | Max error: {np.max(pos_errors):.4f}m")


if __name__ == "__main__":
    main()
