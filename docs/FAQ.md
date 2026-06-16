# Frequently Asked Questions

## Q: What is QMI and why is it used?

A: Quadratic Matrix Inequality (QMI) provides a convex characterization of all system matrices consistent with observed data and bounded noise. It enables data-driven robust control without explicit system identification.

## Q: How does the V-K iteration work?

A: The V-K iteration alternates between fixing the controller K and solving for the Lyapunov matrix P (convex LMI), then fixing P and solving for K (also convex). This heuristic converges to a feasible solution for the BMI.

## Q: Can this work with real UAV hardware?

A: Yes, but with modifications. The current models are simplified. For real hardware, you would need to:
1. Replace the linearized models with identified models from flight data
2. Add sensor models and state estimation (e.g., EKF)
3. Implement the controller in a real-time framework (e.g., ROS2 + PX4)

## Q: What is the ISS bound?

A: Input-to-State Stability (ISS) provides a guaranteed upper bound on the state norm as a function of initial conditions and disturbance magnitude. It ensures the system remains bounded under bounded disturbances.

## Q: How do I tune the robustness parameters?

A: Use the Streamlit app or the `ParameterSweep` utility to systematically explore the effect of uncertainty radius (delta_a, delta_b) and noise level on stability margins.
