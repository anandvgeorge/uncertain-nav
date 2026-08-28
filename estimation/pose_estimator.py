import numpy as np

from estimation.jacobians import compute_jacobian
from estimation.optimizer import gauss_newton_step
from estimation.residuals import compute_residual
from estimation.types import EstimationResult, IterationResult, Pose
from sim.camera import CameraModel
from utils.transforms import exp_so3


def update_pose(
    pose: Pose,
    delta_pose: np.ndarray,
) -> Pose:
    """Update the pose given the delta from optimization."""

    delta_pose = np.asarray(delta_pose, dtype=float)
    if delta_pose.shape != (6,):
        raise ValueError("delta_pose must have shape (6,)")
    if not np.all(np.isfinite(delta_pose)):
        raise ValueError("delta_pose must contain only finite values")

    R, t = pose
    t_new = t + delta_pose[:3]
    R_delta = exp_so3(delta_pose[3:])
    R_new = R_delta @ R

    return R_new, t_new


def estimate_pose(
    landmarks: np.ndarray,
    observations: np.ndarray,
    camera: CameraModel,
    initial_pose: Pose,
    max_iterations: int = 10,
    step_tolerance: float = 1e-8,
) -> EstimationResult:
    """Estimate a camera pose with iterative Gauss-Newton optimization.

    The covariance is the local unit-pixel-noise approximation
    ``pinv(J.T @ J)`` at the final pose.
    """

    if not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(step_tolerance) or step_tolerance <= 0.0:
        raise ValueError("step_tolerance must be a positive finite number")

    R_initial, t_initial = initial_pose
    pose: Pose = (
        np.asarray(R_initial, dtype=float).copy(),
        np.asarray(t_initial, dtype=float).copy(),
    )

    if len(landmarks) < 3:
        raise ValueError("at least three correspondences are required to estimate pose")

    history: list[IterationResult] = []
    converged = False

    residual = compute_residual(
        pose,
        landmarks,
        observations,
        camera,
    )

    for _ in range(max_iterations):
        jacobian = compute_jacobian(
            pose,
            landmarks,
            observations,
            camera,
            base_residual=residual,
        )

        delta_pose = gauss_newton_step(jacobian, residual.reshape(-1))
        step_norm = float(np.linalg.norm(delta_pose))
        pose = update_pose(pose, delta_pose)

        residual = compute_residual(
            pose,
            landmarks,
            observations,
            camera,
        )
        residual_vector = residual.reshape(-1)
        cost = 0.5 * float(residual_vector @ residual_vector)
        history.append(
            IterationResult(
                pose=(pose[0].copy(), pose[1].copy()),
                cost=cost,
                residuals=residual.copy(),
                step_norm=step_norm,
            )
        )

        if step_norm < step_tolerance:
            converged = True
            break

    final_jacobian = compute_jacobian(
        pose,
        landmarks,
        observations,
        camera,
        base_residual=residual,
    )
    information = final_jacobian.T @ final_jacobian
    covariance = np.linalg.pinv(information)
    covariance = 0.5 * (covariance + covariance.T)

    if np.linalg.matrix_rank(final_jacobian) < 6:
        converged = False

    return EstimationResult(
        pose=pose,
        covariance=covariance,
        residuals=residual,
        jacobian=final_jacobian,
        history=history,
        converged=converged,
        iterations=len(history),
    )
