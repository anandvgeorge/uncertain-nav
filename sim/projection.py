import numpy as np

from sim.camera import CameraModel

# fixed rotation: from inertial frame (X forward, Y left, Z up) to optical frame (X right, Y down, Z forward)
R_OPTICAL_FROM_INERTIAL = np.array([
    [0, -1,  0],
    [0,  0, -1],
    [1,  0,  0]
])


def transform_to_camera(
    points_world: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray :
    """Transform points from world frame to camera frame."""
    
    assert points_world.ndim == 2 and points_world.shape[1] == 3
    assert R.shape == (3, 3)
    assert t.shape == (3,)    
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6), "R is not a valid rotation matrix (not orthogonal)"
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6), "R is not a valid rotation matrix (determinant not 1)"
    
    X_rel = points_world - t
    X_inertial = (R.T @ X_rel.T).T  # body frame where X=forward, Y=left, Z=up
    X_optical = (R_OPTICAL_FROM_INERTIAL @ X_inertial.T).T  # optical
    
    return X_optical


def project_normalized(points_cam: np.ndarray) -> np.ndarray:
    """Project 3D points in camera frame to normalized image plane (z=1)."""
    
    assert points_cam.shape[1] == 3
    
    z = points_cam[:, 2:3] 
    points_norm = points_cam[:, :2] / z
    
    assert points_norm.shape[0] == points_cam.shape[0] and points_norm.shape[1] == 2, "Shape mismatch in projection"
    return points_norm


def apply_intrinsics(points_norm: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Apply camera intrinsics to normalized points to get pixel coordinates."""
    
    assert points_norm.ndim == 2 and points_norm.shape[1] == 2
    
    u = cam.fx * points_norm[:, 0] + cam.cx
    v = cam.fy * points_norm[:, 1] + cam.cy
    
    assert u.shape == v.shape == (points_norm.shape[0],), "Shape mismatch in intrinsics application"    
    return np.stack([u, v], axis=1)


def visibility_mask(
    points_pixel: np.ndarray,
    points_depth: np.ndarray,
    img_width: int,
    img_height: int
) -> np.ndarray:
    """Determine which points are visible in the camera's view."""
    
    assert points_pixel.shape[0] == points_depth.shape[0]
    
    u, v = points_pixel[:, 0], points_pixel[:, 1]
    mask = (points_depth > 0) & (u >= 0) & (u < img_width) & (v >= 0) & (v < img_height)
    
    return mask


def project_landmarks(
    landmarks_world: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    cam : CameraModel) :
    """Project 3D landmarks to 2D pixel coordinates and determine visibility."""
    
    X_c = transform_to_camera(landmarks_world, R, t)
    xy = project_normalized(X_c)
    uv = apply_intrinsics(xy, cam)
    
    depth = X_c[:, 2]
    mask = visibility_mask(uv, depth, cam.width, cam.height)
    
    return X_c, uv, depth, mask
