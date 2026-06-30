from sim.camera import CameraModel
from sim.landmarks import create_landmarks
from sim.trajectory import create_trajectory
from sim.measurement import generate_frames

def generate_dataset(cfg: dict):
    # landmarks
    landmarks = create_landmarks(cfg["landmarks"], seed=cfg.get("seed", 0))

    # camera
    cam_cfg = cfg["camera"]
    cam = CameraModel(
        fx=cam_cfg["fx"], fy=cam_cfg["fy"],
        cx=cam_cfg["cx"], cy=cam_cfg["cy"],
        width=cam_cfg["width"], height=cam_cfg["height"],
    )

    # trajectory
    poses = create_trajectory(cfg["trajectory"]).generate()

    # measurements
    measurement_cfg = cfg.get("measurement", {})
    noise_cfg = measurement_cfg.get("noise") if measurement_cfg else None
    noise_seed = cfg.get("seed", 0)
    if noise_cfg:
        noise_seed = noise_cfg.get("seed", measurement_cfg.get("seed", noise_seed))

    frames = generate_frames(
        cam,
        poses,
        landmarks,
        noise_cfg=noise_cfg,
        seed=noise_seed,
    )

    return {
        "landmarks": landmarks,
        "camera": cam,
        "trajectory": poses,
        "frames": frames,
    }
