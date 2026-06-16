"""
Example 5: BMI V-K Iteration

Demonstrates the V-K iteration for robust controller design.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from core.bmi_solver import VKIterator, grid_search_robust_k


def main():
    A0 = np.array([[0.58, 0.08], [-0.04, 0.62]])
    B0 = np.array([[0.18], [0.12]])

    print("Running grid search...")
    K_grid, rho_grid = grid_search_robust_k(
        A0, B0, delta_a=0.05, delta_b=0.04,
        k_range=(-3.0, 3.0), n_grid=15, n_samples=100, seed=42,
    )
    print(f"Grid search: K={K_grid}, worst_rho={rho_grid:.4f}")

    print("\nRunning V-K iteration...")
    vk = VKIterator(A0, B0, delta_a=0.05, delta_b=0.04, max_iter=15)
    success, K_vk, P_vk = vk.solve(n_samples=50, seed=42)
    print(f"V-K success: {success}")
    if K_vk is not None:
        print(f"V-K K: {K_vk}")

        # Validate
        rng = np.random.default_rng(42)
        worst = 0.0
        for _ in range(200):
            da = rng.normal(size=(2, 2)) * 0.05 / np.sqrt(2)
            db = rng.normal(size=(2, 1)) * 0.04
            rho = np.max(np.abs(np.linalg.eigvals((A0 + da) - (B0 + db) @ K_vk)))
            worst = max(worst, rho)
        print(f"Validation worst rho: {worst:.4f}")


if __name__ == "__main__":
    main()
