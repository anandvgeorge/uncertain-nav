from sim.sim import generate_dataset
from viz.scene import SceneVisualizer

def run(cfg: dict):
    # generate the dataset
    data = generate_dataset(cfg)
    cam = data["camera"]
    landmarks = data["landmarks"]
    poses = data["trajectory"]
    frames = data["frames"]

    # visualise
    viz_cfg = cfg["viz"]
    viz = SceneVisualizer(backend=viz_cfg["backend"])
    viz.add_camera_intrinsics(K=cam.K, width=cam.width, height=cam.height)
    viz.add_landmarks(landmarks)
    viz.add_trajectory(poses)
    viz.add_frames(frames)
    viz.render()
