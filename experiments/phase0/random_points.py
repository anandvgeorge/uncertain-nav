from sim.landmarks import LandmarkGenerator
from sim.trajectory import StraightTrajectory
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
    trajectory_cfg = {
        "type": "straight",
        "start": [0, 0, 0],
        "end": [8, 0, 0],
        "orientation": "fixed",
        "euler_angle": [0, 0, 45], # for "fixed" mode, ignored for "look_at" mode
        "look_at": [5, 0, 5]  # for "look_at" mode, ignored for "fixed" mode
    }
    trajectory = StraightTrajectory(trajectory_cfg)
    poses = trajectory.generate()

    # visualise
    # Switch to backend="rerun" for temporal step-by-step camera walk
    viz = SceneVisualizer(backend="rerun")
    viz.add_camera_intrinsics(
        K=[[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        width=640,
        height=480
    )
    viz.add_landmarks(landmarks)
    viz.add_trajectory(poses)
    viz.render()
