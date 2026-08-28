import numpy as np

from estimation.residuals import compute_residual
from estimation.types import Pose
from sim.camera import CameraModel
from utils.transforms import exp_so3


def _apply_pose_perturbation(pose: Pose, delta: np.ndarray) -> Pose:
    """Apply the same six-component increment used by the pose estimator."""

    R, t = pose
    t_new = t + delta[:3]
    R_new = exp_so3(delta[3:]) @ R
    return R_new, t_new


def compute_jacobian(
    pose: Pose,
    landmarks: np.ndarray,
    observations: np.ndarray,
    camera: CameraModel,
    base_residual: np.ndarray,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Compute the residual Jacobian with forward finite differences.

    Columns are ordered as world-frame translation followed by the axis-angle
    rotation increment used by ``pose_estimator.update_pose``::

        [dx, dy, dz, droll, dpitch, dyaw]

    ``base_residual`` must be the residual already calculated at ``pose``.
    Reusing it avoids calculating the same residual again. The returned matrix
    has shape ``(2 * N, 6)``.
    """

    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be a positive finite number")

    base_residual = np.asarray(base_residual, dtype=float)
    expected_shape = (len(landmarks), 2)
    if base_residual.shape != expected_shape:
        raise ValueError(f"base_residual must have shape {expected_shape}")
    if not np.all(np.isfinite(base_residual)):
        raise ValueError("base_residual must contain only finite values")

    base_vector = base_residual.reshape(-1)
    jacobian = np.empty((base_vector.size, 6), dtype=float)

    for i in range(6):
        delta = np.zeros(6, dtype=float)
        delta[i] = epsilon

        perturbed_residual = compute_residual(
            _apply_pose_perturbation(pose, delta),
            landmarks,
            observations,
            camera,
        )
        jacobian[:, i] = (
            perturbed_residual.reshape(-1) - base_vector
        ) / epsilon

    return jacobian
