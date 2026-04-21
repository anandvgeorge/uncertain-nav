# sim/trajectory.py

import numpy as np
from utils.transforms import look_at_rotation, euler_to_R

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
    def _generate(self):
        start = np.array(self.cfg.get("start", [0.0, 0.0, 0.0]), dtype=float)
        end = np.array(self.cfg.get("end", [10.0, 0.0, 0.0]), dtype=float)
        
        # camera orientation options [fixed, tangent, look_at]
        mode = self.cfg.get("orientation", "fixed")
        euler_angle = self.cfg.get("euler_angle", [0.0, 0.0, 0.0]) # for "fixed" mode, ignored otherwise
        target = np.array(self.cfg.get("look_at", [0.0, 0.0, 0.0]), dtype=float)

        poses = []
        for t in self.t_values:
            alpha = t / self.duration
            p = (1 - alpha) * start + alpha * end
            
            if mode == "fixed":
                # convert euler angles to rotation matrix
                R = euler_to_R(euler_angle)

            elif mode == "look_at":
                R = look_at_rotation(p, target)

            else:
                raise ValueError("Unknown orientation mode")
            poses.append((R, p))

        return poses


# class RotationTrajectory(Trajectory):
#     def _generate(self):
#         w = self.cfg.get("angular_rate", 0.5)

#         poses = []
#         for t in self.t_values:
#             p = np.zeros(3)
#             R = rot_z(w * t)
#             poses.append((R, p))

#         return poses


# class HelixTrajectory(Trajectory):
#     def _generate(self):
#         r = self.cfg.get("radius", 2.0)
#         w = self.cfg.get("angular_rate", 0.5)
#         vz = self.cfg.get("vertical_rate", 0.5)

#         poses = []
#         for t in self.t_values:
#             x = r * np.cos(w * t)
#             y = r * np.sin(w * t)
#             z = vz * t

#             p = np.array([x, y, z])
#             R = np.eye(3)
#             poses.append((R, p))

#         return poses


def create_trajectory(cfg):
    traj_type = cfg["type"]

    if traj_type == "straight":
        return StraightTrajectory(cfg)
    # elif traj_type == "rotation":
    #     return RotationTrajectory(cfg)
    # elif traj_type == "helix":
    #     return HelixTrajectory(cfg)
    else:
        raise ValueError(f"Unknown trajectory type: {traj_type}")