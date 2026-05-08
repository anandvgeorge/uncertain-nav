## Simulation

Generates ground truth states and corresponding sensor measurements from explicit models.

### Usage

Import the top level script to generate landmarks, define camera parameters, and the trajectory of the camera to retrieve measurements at each trajectory point.
``` python
from sim.sim import generate_dataset

# reach configuration from yaml file and pass it to generate the dataset
data = generate_dataset(cfg)

cam = data["camera"]            # camera model
landmarks = data["landmarks"]   # generated landmarks
poses = data["trajectory"]      # generated trajectory
frames = data["frames"]         # frame measurements
```
Individual components of simulation can also be used separately as following.

```python
from sim.camera import CameraModel
from sim.landmarks import create_landmarks
from sim.trajectory import create_trajectory
from sim.measurement import generate_frames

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
```
