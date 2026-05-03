from sim.landmarks import LandmarkGenerator
from sim.trajectory import create_trajectory
from sim.camera import CameraModel
from sim.measurement import generate_frames
from viz.scene import SceneVisualizer


if __name__ == "__main__":

    # generate random landmarks
    landmark_generator = LandmarkGenerator(seed=42)
    landmarks = landmark_generator.random_3d(
        n_points=200,
        x_range=(3, 10),
        y_range=(-5, 5),
        z_range=(-5, 5))
    assert landmarks.shape == (200, 3)
    
    # generate trajectory
    straight_trajectory_cfg = {
        "type": "straight",
        "start": [0, 0, 0],
        "end": [8, 0, 0],
        "orientation": "fixed",  # ["fixed", "look_at"]
        "euler_angle": [0, 0, 45], # for "fixed" mode, ignored for "look_at" mode
        "look_at": [5, 0, 5]  # for "look_at" mode, ignored for "fixed" mode
    }
    trajectory = create_trajectory(straight_trajectory_cfg)
    poses = trajectory.generate()
    
    # define camera 
    cam = CameraModel(
        fx=500, fy=500, cx=320, cy=240,
        width=640, height=480
    )
    
    # generate measurements
    frames = generate_frames(cam, poses, landmarks)

    # visualise
    # Switch to backend="rerun" for temporal step-by-step camera walk
    viz = SceneVisualizer(backend="rerun")  # ["matplotlib", "rerun"]
    viz.add_camera_intrinsics(K=cam.K, width=cam.width, height=cam.height)
    viz.add_landmarks(landmarks)
    viz.add_trajectory(poses)
    viz.add_frames(frames)
    viz.render()
