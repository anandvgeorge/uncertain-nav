## State Estimation

Computes state estimates from measurements using defined inference methods.

Comprises below modules:

| Module | Description |
|---|---|
|`types`| Contains data types used in state estimation |
|`residuals`| Contains functions to compute residuals between measurements and predictions |
|`jacobians`| Contains functions to compute Jacobians of the residuals with respect to the state variables |
|`optimizer`| Contains various optimization steps |
|`pose_estimator` | Main entry point for pose estimation pipeline
