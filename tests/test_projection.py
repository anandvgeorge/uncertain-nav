import numpy as np

from sim.camera import CameraModel
from sim.projection import transform_to_camera, project_landmarks


def test_forward_projection():
    R = np.eye(3)
    t = np.zeros(3)

    point = np.array([[1.0, 0.0, 0.0]])  # forward in inertial

    X_c = transform_to_camera(point, R, t)

    assert X_c.shape == (1, 3)
    assert X_c[0, 2] > 0


def test_visibility():
    cam = CameraModel(100, 100, 320, 240, 640, 480)

    R = np.eye(3)
    t = np.zeros(3)

    points = np.array([
        [1.0, 0.0, 0.0],   # visible
        [-1.0, 0.0, 0.0],  # behind camera
    ])

    _, _, _, mask = project_landmarks(points, R, t, cam)

    assert mask[0] == True
    assert mask[1] == False


def test_shapes():
    cam = CameraModel(100, 100, 320, 240, 640, 480)

    R = np.eye(3)
    t = np.zeros(3)

    points = np.random.randn(100, 3)

    X_c, uv, depth, mask = project_landmarks(points, R, t, cam)

    assert X_c.shape == (100, 3)
    assert uv.shape == (100, 2)
    assert depth.shape == (100,)
    assert mask.shape == (100,)
    
def test_known_projection():
    cam = CameraModel(fx=100, fy=100, cx=320, cy=240, width=640, height=480)

    R = np.eye(3)
    t = np.zeros(3)

    # inertial: forward=2, right=1 → (-y) direction
    point = np.array([[2.0, -1.0, 0.0]])

    _, uv, _, mask = project_landmarks(point, R, t, cam)

    expected_u = 100 * 0.5 + 320  # 370
    expected_v = 240

    assert mask[0]
    assert np.allclose(uv[0], [expected_u, expected_v])


def test_optical_axis():
    cam = CameraModel(100, 100, 320, 240, 640, 480)

    R = np.eye(3)
    t = np.zeros(3)

    point = np.array([[5.0, 0.0, 0.0]])

    _, uv, _, _ = project_landmarks(point, R, t, cam)

    assert np.allclose(uv[0], [320, 240])


def test_symmetry():
    cam = CameraModel(100, 100, 320, 240, 640, 480)

    R = np.eye(3)
    t = np.zeros(3)

    left = np.array([[2.0, 1.0, 0.0]])
    right = np.array([[2.0, -1.0, 0.0]])

    _, uv_l, _, _ = project_landmarks(left, R, t, cam)
    _, uv_r, _, _ = project_landmarks(right, R, t, cam)

    assert np.isclose(uv_l[0, 0] + uv_r[0, 0], 2 * cam.cx)


def test_depth_invariance():
    cam = CameraModel(100, 100, 320, 240, 640, 480)

    R = np.eye(3)
    t = np.zeros(3)

    p1 = np.array([[2.0, -1.0, 0.0]])
    p2 = np.array([[4.0, -2.0, 0.0]])  # same ray

    _, uv1, _, _ = project_landmarks(p1, R, t, cam)
    _, uv2, _, _ = project_landmarks(p2, R, t, cam)

    assert np.allclose(uv1, uv2)