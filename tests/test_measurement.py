import numpy as np

from sim.camera import CameraModel
from sim.measurement import generate_frames


def _simple_setup():
    cam = CameraModel(100, 100, 320, 240, 640, 480)

    # 6 landmarks in known positions
    landmarks = np.array([
        [2.0,  0.0,  0.0],   # center
        [2.0, -1.0,  0.0],   # right
        [2.0,  1.0,  0.0],   # left
        [-2.0, 0.0,  0.0],   # behind
        [2.0,  0.0,  1.0],   # up
        [2.0,  0.0, -1.0],   # down
    ])

    poses = [
        (np.eye(3), np.zeros(3))
    ]

    return cam, landmarks, poses


def test_frame_count():
    cam, landmarks, poses = _simple_setup()

    frames = generate_frames(cam, poses, landmarks)

    assert len(frames) == 1


def test_id_preservation():
    cam, landmarks, poses = _simple_setup()

    frames = generate_frames(cam, poses, landmarks)
    frame = frames[0]

    # landmark 3 (behind camera) must be exactly excluded
    expected_ids = np.array([0, 1, 2, 4, 5])
    assert np.array_equal(np.sort(frame.ids), expected_ids)


def test_alignment():
    cam, landmarks, poses = _simple_setup()

    frame = generate_frames(cam, poses, landmarks)[0]

    n = len(frame.ids)

    assert frame.uv.shape[0] == n
    assert frame.points_cam.shape[0] == n
    assert frame.depth.shape[0] == n
    assert frame.rays.shape[0] == n


def test_rays_normalized():
    cam, landmarks, poses = _simple_setup()

    frame = generate_frames(cam, poses, landmarks)[0]

    norms = np.linalg.norm(frame.rays, axis=1)

    assert np.allclose(norms, 1.0)


def test_visibility_filter():
    cam, landmarks, poses = _simple_setup()

    frame = generate_frames(cam, poses, landmarks)[0]

    # ensure no point behind camera is included
    assert not np.any(frame.depth <= 0)


def test_known_pixel_coords():
    # With identity pose, fx=fy=100, cx=320, cy=240:
    # world X=forward -> optical Z, world Y=left -> optical -X, world Z=up -> optical -Y
    # landmark [2,0,0]  -> optical [0,0,2]   -> u=320, v=240
    # landmark [2,-1,0] -> optical [1,0,2]   -> u=370, v=240
    # landmark [2,1,0]  -> optical [-1,0,2]  -> u=270, v=240
    # landmark [2,0,1]  -> optical [0,-1,2]  -> u=320, v=190
    # landmark [2,0,-1] -> optical [0,1,2]   -> u=320, v=290
    cam, landmarks, poses = _simple_setup()
    frame = generate_frames(cam, poses, landmarks)[0]

    expected = {0: (320, 240), 1: (370, 240), 2: (270, 240), 4: (320, 190), 5: (320, 290)}
    for lid, (eu, ev) in expected.items():
        idx = np.where(frame.ids == lid)[0][0]
        assert np.isclose(frame.uv[idx, 0], eu), f"id={lid} u mismatch"
        assert np.isclose(frame.uv[idx, 1], ev), f"id={lid} v mismatch"


def test_depth_equals_cam_z():
    cam, landmarks, poses = _simple_setup()
    frame = generate_frames(cam, poses, landmarks)[0]

    assert np.allclose(frame.depth, frame.points_cam[:, 2])


def test_rays_consistent_with_points_cam():
    cam, landmarks, poses = _simple_setup()
    frame = generate_frames(cam, poses, landmarks)[0]

    norms = np.linalg.norm(frame.points_cam, axis=1, keepdims=True)
    expected_rays = frame.points_cam / norms
    assert np.allclose(frame.rays, expected_rays, atol=1e-6)


def test_uv_within_image_bounds():
    cam, landmarks, poses = _simple_setup()
    frame = generate_frames(cam, poses, landmarks)[0]

    assert np.all(frame.uv[:, 0] >= 0) and np.all(frame.uv[:, 0] < cam.width)
    assert np.all(frame.uv[:, 1] >= 0) and np.all(frame.uv[:, 1] < cam.height)


def test_step_and_pose_stored_correctly():
    cam, landmarks, _ = _simple_setup()
    R0, t0 = np.eye(3), np.zeros(3)
    R1, t1 = np.eye(3), np.array([0.5, 0.0, 0.0])
    poses = [(R0, t0), (R1, t1)]

    frames = generate_frames(cam, poses, landmarks)

    assert frames[0].step == 0
    assert frames[1].step == 1
    assert np.array_equal(frames[0].R, R0) and np.array_equal(frames[0].t, t0)
    assert np.array_equal(frames[1].R, R1) and np.array_equal(frames[1].t, t1)


def test_depth_changes_with_camera_motion():
    # camera moves 0.5 forward (toward landmarks at x=2); depth of landmark 0 must decrease
    cam, landmarks, _ = _simple_setup()
    poses = [
        (np.eye(3), np.zeros(3)),
        (np.eye(3), np.array([0.5, 0.0, 0.0]))
    ]
    frames = generate_frames(cam, poses, landmarks)

    ids_0, ids_1 = frames[0].ids, frames[1].ids
    common = np.intersect1d(ids_0, ids_1)
    assert len(common) > 0

    for lid in common:
        d0 = frames[0].depth[frames[0].ids == lid][0]
        d1 = frames[1].depth[frames[1].ids == lid][0]
        assert d1 < d0, f"Expected depth to decrease for landmark {lid} as camera moves closer"


def test_multiple_frames_consistency():
    cam, landmarks, _ = _simple_setup()

    poses = [
        (np.eye(3), np.zeros(3)),
        (np.eye(3), np.array([0.5, 0.0, 0.0]))
    ]

    frames = generate_frames(cam, poses, landmarks)

    ids_0 = frames[0].ids
    ids_1 = frames[1].ids

    # IDs must always be subset of original
    assert np.all(ids_0 < len(landmarks))
    assert np.all(ids_1 < len(landmarks))

    # common IDs should exist
    common = np.intersect1d(ids_0, ids_1)
    assert len(common) > 0
    