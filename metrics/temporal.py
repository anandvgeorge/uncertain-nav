import numpy as np


def get_common_ids(frame_t, frame_t1):
    return sorted(set(frame_t.ids).intersection(frame_t1.ids))


def align_common_indices(frame_t, frame_t1):
    common = get_common_ids(frame_t, frame_t1)

    if not common:
        return None, None

    map_t  = {id: i for i, id in enumerate(frame_t.ids)}
    map_t1 = {id: i for i, id in enumerate(frame_t1.ids)}

    idx_t  = np.array([map_t[id] for id in common])
    idx_t1 = np.array([map_t1[id] for id in common])

    return idx_t, idx_t1


def pixel_displacement(frame_t, frame_t1):
    idx_t, idx_t1 = align_common_indices(frame_t, frame_t1)

    if idx_t is None:
        return 0.0

    uv_t  = frame_t.uv[idx_t]
    uv_t1 = frame_t1.uv[idx_t1]

    disp = np.linalg.norm(uv_t - uv_t1, axis=1)
    return float(np.mean(disp))


def parallax(frame_t, frame_t1):
    idx_t, idx_t1 = align_common_indices(frame_t, frame_t1)

    if idx_t is None:
        return 0.0

    rays_t  = frame_t.rays[idx_t]
    rays_t1 = frame_t1.rays[idx_t1]

    cos_angles = np.sum(rays_t * rays_t1, axis=1)
    np.clip(cos_angles, -1.0, 1.0, out=cos_angles)

    angles = np.arccos(cos_angles)
    return float(np.mean(angles))
