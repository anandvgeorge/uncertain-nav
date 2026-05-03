# sim/trajectory.py

import numpy as np
from utils.transforms import look_at_rotation, euler_to_R, rot_x, rot_y, rot_z

class Trajectory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = cfg.get("dt", 0.1)
        self.duration = cfg.get("duration", 10.0)
        self.t_values = np.arange(0.0, self.duration, self.dt)

        self._poses = None  # cache

    def generate(self):
        if self._poses is None:
            self._poses = self._generate()
        return self._poses

    def _generate(self):
        raise NotImplementedError

    def positions(self):
        poses = self.generate()
        return np.array([p for _, p in poses])

    def rotations(self):
        poses = self.generate()
        return np.array([R for R, _ in poses])

    def times(self):
        return self.t_values.copy()


class StraightTrajectory(Trajectory):
    """
    Linear interpolation from start to end.

    Config keys:
        start        : [x, y, z]  (default [0,0,0])
        end          : [x, y, z]  (default [10,0,0])
        orientation  : "fixed" | "look_at"
        euler_angle  : [rx, ry, rz] degrees   (fixed mode)
        look_at      : [x, y, z]              (look_at mode)

    Lateral motion: set start=[0,0,0], end=[0,d,0], orientation="fixed".
    """

    @classmethod
    def from_params(
        cls,
        start=(0.0, 0.0, 0.0),
        end=(10.0, 0.0, 0.0),
        orientation="fixed",
        euler_angle=(0.0, 0.0, 0.0),
        look_at=(0.0, 0.0, 0.0),
        dt=0.1,
        duration=10.0,
    ):
        cfg = {
            "type": "straight",
            "start": list(start),
            "end": list(end),
            "orientation": orientation,
            "euler_angle": list(euler_angle),
            "look_at": list(look_at),
            "dt": dt,
            "duration": duration,
        }
        return cls(cfg)

    def _generate(self):
        start = np.array(self.cfg.get("start", [0.0, 0.0, 0.0]), dtype=float)
        end = np.array(self.cfg.get("end", [10.0, 0.0, 0.0]), dtype=float)

        mode = self.cfg.get("orientation", "fixed")
        euler_angle = self.cfg.get("euler_angle", [0.0, 0.0, 0.0])
        target = np.array(self.cfg.get("look_at", [0.0, 0.0, 0.0]), dtype=float)

        poses = []
        for t in self.t_values:
            alpha = t / self.duration
            p = (1 - alpha) * start + alpha * end

            if mode == "fixed":
                R = euler_to_R(euler_angle)
            elif mode == "look_at":
                R = look_at_rotation(p, target)
            else:
                raise ValueError(f"Unknown orientation mode: {mode!r}")
            poses.append((R, p))

        return poses


class CircularTrajectory(Trajectory):
    """
    Camera orbits around a center point at constant radius and angular rate.

    Config keys:
        center        : [x, y, z]  world-frame orbit center  (default [0,0,0])
        radius        : float      orbit radius              (default 5.0)
        angular_rate  : float      rad/s, CCW when positive  (default 0.5)
        height        : float      constant Z above center   (default 0.0)
        look_at_center: bool       face center each step     (default True)
        euler_angle   : [rx,ry,rz] degrees, used when look_at_center=False
    """

    @classmethod
    def from_params(
        cls,
        center=(0.0, 0.0, 0.0),
        radius=5.0,
        angular_rate=0.5,
        height=0.0,
        look_at_center=True,
        euler_angle=(0.0, 0.0, 0.0),
        dt=0.1,
        duration=10.0,
    ):
        cfg = {
            "type": "circular",
            "center": list(center),
            "radius": radius,
            "angular_rate": angular_rate,
            "height": height,
            "look_at_center": look_at_center,
            "euler_angle": list(euler_angle),
            "dt": dt,
            "duration": duration,
        }
        return cls(cfg)

    def _generate(self):
        center = np.array(self.cfg.get("center", [0.0, 0.0, 0.0]), dtype=float)
        r = self.cfg.get("radius", 5.0)
        w = self.cfg.get("angular_rate", 0.5)
        height = self.cfg.get("height", 0.0)
        look_center = self.cfg.get("look_at_center", True)
        euler_angle = self.cfg.get("euler_angle", [0.0, 0.0, 0.0])

        poses = []
        for t in self.t_values:
            x = center[0] + r * np.cos(w * t)
            y = center[1] + r * np.sin(w * t)
            z = center[2] + height
            p = np.array([x, y, z])

            if look_center:
                R = look_at_rotation(p, center)
            else:
                R = euler_to_R(euler_angle)
            poses.append((R, p))

        return poses


class PureRotationTrajectory(Trajectory):
    """
    Camera stays fixed in world; only orientation changes.

    Config keys:
        position      : [x, y, z]  camera position         (default [0,0,0])
        angular_rate  : float      rad/s                   (default 0.5)
        axis          : "x"|"y"|"z"  rotation axis         (default "z")
    """

    @classmethod
    def from_params(
        cls,
        position=(0.0, 0.0, 0.0),
        angular_rate=0.5,
        axis="z",
        dt=0.1,
        duration=10.0,
    ):
        cfg = {
            "type": "rotation",
            "position": list(position),
            "angular_rate": angular_rate,
            "axis": axis,
            "dt": dt,
            "duration": duration,
        }
        return cls(cfg)

    def _generate(self):
        p = np.array(self.cfg.get("position", [0.0, 0.0, 0.0]), dtype=float)
        w = self.cfg.get("angular_rate", 0.5)
        axis = self.cfg.get("axis", "z")

        _rot = {"x": rot_x, "y": rot_y, "z": rot_z}
        if axis not in _rot:
            raise ValueError(f"Unknown axis {axis!r}. Use 'x', 'y', or 'z'.")
        rot_fn = _rot[axis]

        poses = []
        for t in self.t_values:
            R = rot_fn(w * t)
            poses.append((R, p.copy()))
        return poses


def create_trajectory(cfg):
    traj_type = cfg["type"]

    if traj_type == "straight":
        return StraightTrajectory(cfg)
    elif traj_type == "circular":
        return CircularTrajectory(cfg)
    elif traj_type == "rotation":
        return PureRotationTrajectory(cfg)
    else:
        raise ValueError(f"Unknown trajectory type: {traj_type!r}")