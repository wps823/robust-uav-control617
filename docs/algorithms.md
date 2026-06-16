# Algorithm Documentation

## Core Algorithms

### 1. Quadratic Matrix Inequality (QMI)

The QMI captures all system matrices (A, B) consistent with observed data:

```
Sigma_0 = {(A, B) : Q_0(A, B) >= 0}
```

where Q_0 is constructed from the data matrices X^-, X^+, U^- and noise bound.

**Implementation:** `src/core/qmi.py`

### 2. S-Procedure

The S-procedure reduces robust stability conditions to a finite set of LMI conditions:

```
Find tau_i >= 0:  N_s + sum(tau_i * M_i) < 0
```

**Implementation:** `src/core/s_procedure.py`

### 3. Lyapunov Stability Analysis

Discrete-time Lyapunov equation:

```
A_cl^T P A_cl - P + Q = 0
```

Solved via vectorization: `vec(P) = (I - kron(A_cl^T, A_cl^T))^{-1} vec(Q)`

**Implementation:** `src/core/lyapunov.py`

### 4. BMI V-K Iteration

Iterative algorithm for BMI feasibility:

1. Fix K, solve convex LMI for P
2. Fix P, solve convex LMI for K
3. Iterate until convergence

**Implementation:** `src/core/bmi_solver.py`

### 5. ISS Analysis

Input-to-State Stability guarantees:

```
||x(t)|| <= c * (1 - rho)^{t/2} ||x(0)|| + gamma * epsilon
```

where rho = alpha / (2 * lambda_max(P)) and gamma depends on beta, alpha, and P.

**Implementation:** `src/core/lyapunov.py::compute_iss_parameters`

### 6. System Identification

Least squares estimation:

```
[A, B] = X^+ [X^-; U^-]^dagger
```

Regularized version adds ridge penalty for ill-conditioned problems.

**Implementation:** `src/utils/data_loader.py::SystemIdentifier`
