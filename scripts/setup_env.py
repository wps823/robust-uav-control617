"""Environment setup script."""

import subprocess
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def check_dependencies():
    required = {
        "numpy": "numpy",
        "scipy": "scipy",
        "cvxpy": "cvxpy",
        "matplotlib": "matplotlib",
        "streamlit": "streamlit",
        "plotly": "plotly",
    }
    missing = []
    for pkg, import_name in required.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)
    return missing


def install_dependencies():
    missing = check_dependencies()
    if missing:
        print(f"Installing missing dependencies: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
    else:
        print("All dependencies are installed.")


def verify_installation():
    print("\nVerifying installation...")
    try:
        import numpy as np
        from models.uav_2d import UAV2D
        from controllers.robust_controller import RobustStateFeedback
        uav = UAV2D()
        a, b = uav.get_nominal()
        ctrl = RobustStateFeedback()
        ctrl.design_from_nominal(a, b)
        print("Installation verified successfully!")
        return True
    except Exception as e:
        print(f"Verification failed: {e}")
        return False


def main():
    install_dependencies()
    verify_installation()


if __name__ == "__main__":
    main()
