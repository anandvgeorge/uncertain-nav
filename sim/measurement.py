import numpy as np

from sim.projection import project_landmarks

class FrameMeasurement:
    def __init__(
        self,
        step,
        ids,
        points_cam,
        uv,
        depth,
        rays,
        R,
        t,
        uv_clean=None,
        noise_px=None,
    ):
        self.step = step
        self.ids = ids                      # (M,)
        self.points_cam = points_cam        # (M, 3)
        self.uv = uv                        # (M, 2) observed pixel measurements
        self.uv_clean = uv if uv_clean is None else uv_clean
        self.noise_px = np.zeros_like(uv) if noise_px is None else noise_px
        self.depth = depth
        self.rays = rays                    # (M, 3)
        self.R = R                          # (3, 3)  # simulation metadata
        self.t = t                          # (3,)    # simulation metadata


def add_measurement_noise(uv, noise_cfg=None, rng=None):
    """Add Gaussian pixel noise to ideal image measurements."""

    uv = np.asarray(uv, dtype=float)
    assert uv.ndim == 2 and uv.shape[1] == 2

    if not noise_cfg:
        noise_px = np.zeros_like(uv)
        return uv.copy(), noise_px

    enabled = noise_cfg.get("enabled", True)
    if not enabled:
        noise_px = np.zeros_like(uv)
        return uv.copy(), noise_px

    sigma_px = float(noise_cfg.get("sigma_px", 0.0))
    sigma = np.array([
        float(noise_cfg.get("sigma_u", sigma_px)),
        float(noise_cfg.get("sigma_v", sigma_px)),
    ])

    assert np.all(sigma >= 0.0), "Measurement noise sigma must be non-negative"

    if rng is None:
        rng = np.random.default_rng(noise_cfg.get("seed", 0))

    noise_px = rng.normal(loc=0.0, scale=sigma, size=uv.shape)
    return uv + noise_px, noise_px


def generate_frames(cam, poses, landmarks, noise_cfg=None, seed=0):
    """Generate frame-wise measurements from simulation."""

    assert isinstance(poses, (list, tuple))
    assert landmarks.ndim == 2 and landmarks.shape[1] == 3

    frames = []
    rng = np.random.default_rng(seed)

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
        uv_clean_vis = uv[mask]
        uv_vis, noise_px = add_measurement_noise(uv_clean_vis, noise_cfg, rng)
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
                uv_clean=uv_clean_vis,
                noise_px=noise_px,
            )
        )

    return frames
