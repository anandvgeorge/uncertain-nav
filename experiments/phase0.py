from sim.sim import generate_dataset
from metrics.phase0_metrics import compute_metrics
from viz.scene import SceneVisualizer

def run(cfg: dict):
    # generate the dataset
    data = generate_dataset(cfg)
    cam = data["camera"]
    landmarks = data["landmarks"]
    poses = data["trajectory"]
    frames = data["frames"]
    
    # compute metrics
    metrics = compute_metrics(frames)

    # visualise
    viz_cfg = cfg["viz"]
    viz = SceneVisualizer(backend=viz_cfg["backend"])
    viz.add_camera_intrinsics(K=cam.K, width=cam.width, height=cam.height)
    viz.add_landmarks(landmarks)
    viz.add_trajectory(poses)
    viz.add_frames(frames)
    viz.add_metrics(metrics)
    viz.render()
