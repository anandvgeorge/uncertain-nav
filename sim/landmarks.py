import numpy as np


class LandmarkGenerator:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def random_3d(
        self,
        n_points: int = 100,
        x_range=(-5, 5),
        y_range=(-5, 5),
        z_range=(3, 10)
):
        """
        Generate random 3D landmarks within given bounds.

        Constraints:
        - z > 0 (in front of camera initially)
        """
        x = self.rng.uniform(*x_range, n_points)
        y = self.rng.uniform(*y_range, n_points)
        z = self.rng.uniform(*z_range, n_points)

        points = np.stack([x, y, z], axis=1)
        return points

    def planar(
        self,
        n_points: int = 100,
        plane_z: float = 5.0,
        x_range=(-5, 5),
        y_range=(-5, 5)
    ):
        """
        Generate landmarks on a plane (degenerate case).
        """
        x = self.rng.uniform(*x_range, n_points)
        y = self.rng.uniform(*y_range, n_points)
        z = np.full(n_points, plane_z)

        points = np.stack([x, y, z], axis=1)
        return points

    def corridor(
        self,
        n_points: int = 100,
        length=20,
        width=2,
        height_range=(2, 5)
    ):
        """
        Generate corridor-like structure (points along two walls).
        """
        n_half = n_points // 2

        # Left wall
        x_left = self.rng.uniform(0, length, n_half)
        y_left = np.full(n_half, -width / 2)
        z_left = self.rng.uniform(*height_range, n_half)

        # Right wall
        x_right = self.rng.uniform(0, length, n_half)
        y_right = np.full(n_half, width / 2)
        z_right = self.rng.uniform(*height_range, n_half)

        points_left = np.stack([x_left, y_left, z_left], axis=1)
        points_right = np.stack([x_right, y_right, z_right], axis=1)

        points = np.vstack([points_left, points_right])
        return points

    def from_file(self, path: str):
        """
        Load landmarks from file (Nx3 format).
        """
        points = np.loadtxt(path)
        assert points.shape[1] == 3, "Expected Nx3 format"
        return points


def create_landmarks(cfg: dict, seed: int = 0) -> np.ndarray:
    """
    Create landmarks from a config dict.

    Config keys:
        type        : "random_3d" | "planar" | "corridor" | "file"

        random_3d:
            n_points  : int
            x_range   : [min, max]
            y_range   : [min, max]
            z_range   : [min, max]

        planar:
            n_points  : int
            plane_z   : float
            x_range   : [min, max]
            y_range   : [min, max]

        corridor:
            n_points     : int
            length       : float
            width        : float
            height_range : [min, max]

        file:
            path      : str
    """
    gen = LandmarkGenerator(seed=seed)
    lm_type = cfg["type"]

    if lm_type == "random_3d":
        return gen.random_3d(
            n_points=cfg.get("n_points", 100),
            x_range=cfg.get("x_range", (-5, 5)),
            y_range=cfg.get("y_range", (-5, 5)),
            z_range=cfg.get("z_range", (3, 10)),
        )
    elif lm_type == "planar":
        return gen.planar(
            n_points=cfg.get("n_points", 100),
            plane_z=cfg.get("plane_z", 5.0),
            x_range=cfg.get("x_range", (-5, 5)),
            y_range=cfg.get("y_range", (-5, 5)),
        )
    elif lm_type == "corridor":
        return gen.corridor(
            n_points=cfg.get("n_points", 100),
            length=cfg.get("length", 20),
            width=cfg.get("width", 2),
            height_range=cfg.get("height_range", (2, 5)),
        )
    elif lm_type == "file":
        return gen.from_file(cfg["path"])
    else:
        raise ValueError(f"Unknown landmark type: {lm_type!r}")
