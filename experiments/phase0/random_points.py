from sim.landmarks import LandmarkGenerator
from sim.trajectory import StraightTrajectory
from viz.plot_3d import render_landmarks, render_trajectory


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
        "look_at": [5, 0, 5] # for "look_at" mode, ignored for "fixed"
    }
    trajectory = StraightTrajectory(trajectory_cfg)
    positions = trajectory.positions()
    
    # generate camera measurements
    
    # visualise
    render_landmarks(landmarks)
    