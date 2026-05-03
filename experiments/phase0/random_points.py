import argparse
from pathlib import Path

from sim.camera import CameraModel
from viz.scene import SceneVisualizer
from sim.landmarks import create_landmarks
from sim.trajectory import create_trajectory
from sim.measurement import generate_frames
from utils.config import load_config

_DEFAULT_CFG = Path(__file__).parent.parent.parent/ "configs" / "phase0_random_points.yaml"


def run(cfg: dict):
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
    frames = generate_frames(cam, poses, landmarks)

    # visualise
    viz_cfg = cfg.get("viz", {})
    viz = SceneVisualizer(backend=viz_cfg.get("backend", "matplotlib"))
    viz.add_camera_intrinsics(K=cam.K, width=cam.width, height=cam.height)
    viz.add_landmarks(landmarks)
    viz.add_trajectory(poses)
    viz.add_frames(frames)
    viz.render()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "-c",
        default=str(_DEFAULT_CFG),
        help="Path to YAML scenario config (default: configs/phase0_random_points.yaml)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run(cfg)
