import numpy as np

from estimation.types import Pose
from sim.camera import CameraModel
from sim.projection import project_landmarks


def compute_residual(
    pose: Pose,
    landmarks: np.ndarray,
    observations: np.ndarray,
    camera: CameraModel,
) -> np.ndarray:
    """Compute fixed-correspondence residuals as observation - prediction.

    ``landmarks[i]`` and ``observations[i]`` must describe the same landmark.
    The correspondence set is intentionally not filtered by predicted
    visibility because it must remain fixed throughout pose optimization.
    """

    landmarks = np.asarray(landmarks, dtype=float)
    observations = np.asarray(observations, dtype=float)

    if landmarks.ndim != 2 or landmarks.shape[1] != 3:
        raise ValueError("landmarks must have shape (N, 3)")
    if observations.ndim != 2 or observations.shape[1] != 2:
        raise ValueError("observations must have shape (N, 2)")
    if len(landmarks) != len(observations):
        raise ValueError(
            "landmarks and observations must contain the same number of "
            "correspondences"
        )
    if len(landmarks) == 0:
        raise ValueError("at least one landmark-observation correspondence is required")
    if not np.all(np.isfinite(landmarks)) or not np.all(np.isfinite(observations)):
        raise ValueError("landmarks and observations must contain only finite values")

    R, t = pose
    if R.shape != (3, 3):
        raise ValueError("R must have shape (3, 3)")
    if t.shape != (3,):
        raise ValueError("t must have shape (3,)")

    _, uv_pred, depth, _ = project_landmarks(landmarks, R, t, camera)

    if np.any(depth <= 1e-8):
        raise ValueError("the current pose places a correspondence behind the camera")
    if not np.all(np.isfinite(uv_pred)):
        raise ValueError("the current pose produces non-finite pixel predictions")

    return observations - uv_pred
