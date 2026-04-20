# UncertainNav - Development Roadmap

This document defines the phased development plan for building an uncertainty-aware estimation, planning, and control pipeline from first principles.

It is a **living document**. Changes must preserve reproducibility across tagged phases.


## Global Principles

- Deterministic experiments (fixed seeds)
- Minimal dependencies:
  - NumPy / Eigen
  - GTSAM (from Phase 2 onward)
- No hidden state across phases
- Each phase must be independently runnable

Each phase must include:
- runnable script
- config file
- expected outputs (plots + explanation)


## Phase 0 - Geometry Sandbox

**Tag**: `v0.1-geometry`

### Goal
Expose projection and motion structure without noise.

### Scope
- Static 3D landmarks
- Analytic camera trajectory
- Pinhole projection (noise-free)

### Deliverables
- Projection module
- Trajectory generator
- Visualization (2D + 3D)

### Experiments
- Straight motion
- Lateral motion
- Pure rotation

### Output
- Feature motion plots
- Identification of degeneracy cases


## Phase 1 - Noisy Measurements

**Tag**: `v0.2-noise`

### Goal
Understand measurement noise propagation.

### Scope
- Add Gaussian pixel noise
- Residual formulation
- Single-frame pose estimation

### Deliverables
- Residual computation
- Least-squares solver

### Experiments
- Noise magnitude variation
- Depth variation

### Output
- Residual distributions
- Sensitivity plots


## Phase 2 - Multi-view Estimation

**Tag**: `v0.3-multiview`

### Goal
Introduce geometric constraints across time.

### Scope
- Sliding window (poses)
- Multi-view landmark constraints
- Nonlinear optimization

### Deliverables
- Factor graph (GTSAM)
- Jacobian extraction

### Experiments
- Window size variation
- Feature distribution variation

### Output
- Eigenvalues of JᵀJ
- Directional uncertainty visualization


## Phase 3 - IMU Integration

**Tag**: `v0.4-imu`

### Goal
Combine process and measurement uncertainty.

### Scope
- IMU simulation (gyro, accel, bias)
- State propagation
- Fusion with vision

### Deliverables
- Process model
- Combined optimization

### Experiments
- Vision-only vs IMU-only vs fused
- Bias drift

### Output
- Trajectory drift plots
- Covariance evolution


## Phase 4 - Failure Modes

**Tag**: `v0.5-degeneracy`

### Goal
Expose estimator failure conditions.

### Scope
- Feature dropout
- Planar scenes
- Outliers

### Deliverables
- Robust loss (Huber)
- Failure injection tools

### Experiments
- Low parallax
- Sparse features
- Incorrect correspondences

### Output
- Condition number trends
- Covariance vs failure mismatch


## Phase 5 - Uncertainty Metrics

**Tag**: `v0.6-metrics`

### Goal
Move beyond raw covariance.

### Scope
Compute:
- trace(Σ)
- min eigenvalue
- condition number
- feature statistics

### Deliverables
- Metric module
- Comparison plots

### Experiments
- Metric vs failure correlation

### Output
- Reliability analysis of metrics


## Phase 6 - Trajectory Evaluation

**Tag**: `v0.7-planning`

### Goal
Link motion to uncertainty evolution.

### Scope
- Candidate trajectory generation
- Forward simulation + estimation
- Cost evaluation

### Deliverables
- Rollout engine
- Cost function

### Experiments
- Straight vs lateral vs zig-zag
- Feature-rich vs degraded scenes

### Output
- Trajectory vs uncertainty plots


## Phase 7 - Closed-loop Control

**Tag**: `v0.8-control`

### Goal
Separate planning and control roles.

### Scope
- Simple dynamics model
- Controller (PID/geometric)
- Gain modulation using uncertainty

### Deliverables
- Control loop
- Tracking metrics

### Experiments
- Same trajectory under varying uncertainty
- Aggressive vs conservative control

### Output
- Tracking error vs uncertainty


## Phase 8 - Active Perception

**Tag**: `v0.9-active`

### Goal
Enable estimation-aware motion.

### Scope
- Information gain in cost
- Trajectory adaptation

### Deliverables
- Augmented cost function

### Experiments
- Trade-off: path optimality vs observability

### Output
- Behavioral shift visualization


## Phase 9 - Real Data Validation

**Tag**: `v1.0-real`

### Goal
Validate against real-world data.

### Scope
- Integrate EuRoC dataset
- Adapt pipeline

### Deliverables
- Data loader
- Evaluation scripts

### Experiments
- Predicted vs actual failure comparison

### Output
- Model mismatch analysis


## Repository Structure

```
uncertain-nav/
    docs/
        roadmap.md
        theory.md
    sim/
    estimation/
    metrics/
    planning/
    control/
    experiments/
    configs/
```

## Constraint

A phase is complete only if it exposes a new observable structure or failure mode.

No phase should exist purely for code expansion.