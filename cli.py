"""Command-line interface for Robust UAV Control.

Usage:
    python cli.py run-experiments
    python cli.py benchmark
    python cli.py test
    python cli.py app
    python cli.py uav-sim --horizon 200 --noise 0.03
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Robust UAV Control CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python cli.py run-experiments       Run all verification experiments
    python cli.py benchmark             Run performance benchmarks
    python cli.py test                  Run unit tests
    python cli.py app                   Launch Streamlit web app
    python cli.py uav-sim -n 200 -s 42  Simulate UAV trajectory
        """,
    )
    subparsers = parser.add_subparsers(dest="command")

    # run-experiments
    exp_parser = subparsers.add_parser("run-experiments", help="Run all experiments")
    exp_parser.add_argument("--suite", choices=["core", "disturbance", "comparative", "sysid", "all"],
                            default="all", help="Experiment suite to run")

    # benchmark
    subparsers.add_parser("benchmark", help="Run performance benchmarks")

    # test
    subparsers.add_parser("test", help="Run unit tests")

    # app
    app_parser = subparsers.add_parser("app", help="Launch Streamlit app")
    app_parser.add_argument("--port", type=int, default=8501, help="Port number")

    # uav-sim
    sim_parser = subparsers.add_parser("uav-sim", help="Simulate UAV trajectory")
    sim_parser.add_argument("-n", "--horizon", type=int, default=100, help="Simulation horizon")
    sim_parser.add_argument("--noise", type=float, default=0.02, help="Noise std")
    sim_parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed")
    sim_parser.add_argument("--method", choices=["pole_placement", "lqr"], default="lqr",
                            help="Controller design method")

    args = parser.parse_args()

    if args.command == "run-experiments":
        run_experiments(args.suite)
    elif args.command == "benchmark":
        run_benchmark()
    elif args.command == "test":
        run_tests()
    elif args.command == "app":
        run_app(args.port)
    elif args.command == "uav-sim":
        run_uav_sim(args)
    else:
        parser.print_help()


def run_experiments(suite: str):
    import subprocess
    base = Path(__file__).parent / "experiments"
    suites = {
        "core": ["run_all.py"],
        "disturbance": ["disturbance_experiments.py"],
        "comparative": ["comparative_experiments.py"],
        "sysid": ["system_identification_experiments.py"],
        "all": ["run_all.py", "disturbance_experiments.py", "comparative_experiments.py",
                "system_identification_experiments.py"],
    }
    for script in suites.get(suite, []):
        print(f"\n{'='*60}")
        print(f"Running {script}")
        print(f"{'='*60}")
        subprocess.run([sys.executable, str(base / script)], check=False)


def run_benchmark():
    import subprocess
    base = Path(__file__).parent / "experiments"
    subprocess.run([sys.executable, str(base / "benchmark.py")], check=False)


def run_tests():
    import subprocess
    base = Path(__file__).parent / "tests"
    subprocess.run([sys.executable, str(base / "test_core_standalone.py")], check=False)


def run_app(port: int):
    import subprocess
    base = Path(__file__).parent / "web_app" / "app.py"
    subprocess.run(["streamlit", "run", str(base), "--server.port", str(port)], check=False)


def run_uav_sim(args):
    import numpy as np
    from models.uav_2d import UAV2D
    from controllers.robust_controller import RobustStateFeedback

    uav = UAV2D(dt=0.1, mass=1.0)
    a, b = uav.get_nominal()
    ctrl = RobustStateFeedback()
    ctrl.design_from_nominal(a, b, method=args.method)

    x0 = np.array([2.0, -1.0, 0.0, 0.0])
    states, inputs = uav.simulate_trajectory(
        x0, ctrl, horizon=args.horizon, noise_std=args.noise, seed=args.seed,
    )

    print(f"Simulation complete: {args.horizon} steps")
    print(f"Final position: ({states[0,-1]:.3f}, {states[1,-1]:.3f})")
    print(f"Max position error: {np.max(np.linalg.norm(states[:2,:], axis=0)):.3f}")
    print(f"Mean control effort: {np.mean(np.linalg.norm(inputs, axis=0)**2):.3f}")


if __name__ == "__main__":
    main()
