import numpy as np


def depth_stats(frame):
    """Compute depth statistics for a given frame."""
    depth = frame.depth
    assert depth.ndim == 1

    if len(depth) == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }

    return {
        "mean": float(np.mean(depth)),
        "median": float(np.median(depth)),
        "std": float(np.std(depth)),
        "min": float(np.min(depth)),
        "max": float(np.max(depth)),
    }


def ray_spread(frame):
    """Compute the ray spread for a given frame."""
    rays = frame.rays
    n = len(rays)

    if n < 2:
        return 0.0

    dots = rays @ rays.T
    np.clip(dots, -1.0, 1.0, out=dots)

    angles = np.arccos(dots)

    mask = ~np.eye(n, dtype=bool)
    angles = angles[mask]

    return float(np.mean(angles))


def visibility_count(frame):
    """Compute the visibility count for a given frame."""
    return int(len(frame.ids))
