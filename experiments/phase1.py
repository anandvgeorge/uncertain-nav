from sim.sim import generate_dataset
from viz.scene import SceneVisualizer

def run(cfg: dict):
    # generate the dataset with noise
    data = generate_dataset(cfg)
    cam = data["camera"]
    landmarks = data["landmarks"]
    poses = data["trajectory"]
    frames = data["frames"]

