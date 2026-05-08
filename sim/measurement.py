import numpy as np

from sim.projection import project_landmarks

class FrameMeasurement:
    def __init__(self, step, ids, points_cam, uv, depth, rays, R, t):
        self.step = step
        self.ids = ids                      # (M,)
        self.points_cam = points_cam        # (M, 3)
        self.uv = uv                        # (M, 2)
        self.depth = depth
        self.rays = rays                    # (M, 3)
        self.R = R                          # (3, 3)  # simulation metadata
        self.t = t                          # (3,)    # simulation metadata


def generate_frames(cam, poses, landmarks):
    """Generate frame-wise measurements from simulation."""

    assert isinstance(poses, (list, tuple))
    assert landmarks.ndim == 2 and landmarks.shape[1] == 3

    frames = []

    # global, immutable IDs
    landmark_ids = np.arange(len(landmarks))

    for step, (R, t) in enumerate(poses):
        assert isinstance(step, int)
        assert R.shape == (3, 3)
        assert t.shape == (3,)

        # project
        X_c, uv, depth, mask = project_landmarks(landmarks, R, t, cam)

        # extract visible subset
        ids = landmark_ids[mask]
        X_c_vis = X_c[mask]
        uv_vis = uv[mask]
        depth_vis = depth[mask]

        # alignment invariant
        assert (
            len(ids)
            == len(X_c_vis)
            == len(uv_vis)
        )

        # rays (safe normalization)
        norms = np.linalg.norm(X_c_vis, axis=1, keepdims=True)
        rays = X_c_vis / (norms + 1e-8)

        assert rays.shape == X_c_vis.shape

        frames.append(
            FrameMeasurement(
                step=step,
                ids=ids,
                points_cam=X_c_vis,
                uv=uv_vis,
                depth=depth_vis,
                rays=rays,
                R=R,
                t=t,
            )
        )

    return frames
