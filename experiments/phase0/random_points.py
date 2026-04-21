from sim.landmarks import LandmarkGenerator
from viz.plot_3d import render_landmarks


if __name__ == "__main__":
    
    # generate random landmarks
    landmark_generator = LandmarkGenerator(seed=42)
    landmarks = landmark_generator.random_3d(n_points=200)
    assert landmarks.shape == (200, 3)
    
    # generate trajectory
    
    # generate camera measurements
    
    # visualise
    render_landmarks(landmarks)
    