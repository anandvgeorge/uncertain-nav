from abc import ABC, abstractmethod

import numpy as np


class Backend(ABC):
    """
    Abstract protocol for SceneVisualizer backends.

    Each backend receives the same data through the same interface.
    Only the rendering / logging output differs.

    Lifecycle per render() call:
        1. log_static_landmarks()     — called once before stepping
        2. log_trajectory_step()      — called once per trajectory pose
        3. finalize()                 — called after all steps
    """

    @abstractmethod
    def log_static_landmarks(self, points: np.ndarray) -> None:
        """
        Log landmark point cloud.  Called once at the start of render().

        Args:
            points: (N, 3) world-frame landmark positions
        """

    @abstractmethod
    def log_trajectory_step(
        self,
        step: int,
        positions_so_far: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
    ) -> None:
        """
        Log the state of the scene at a single trajectory step.

        Args:
            step:              integer frame / step index
            positions_so_far:  (step+1, 3) camera positions up to this step
                               (grows the path line in temporal backends)
            R:                 (3, 3) rotation matrix — world-to-camera
                               (R @ (p_world - t) = p_cam)
            t:                 (3,)   camera position in world frame
        """

    @abstractmethod
    def log_frame_observations(
        self,
        step: int,
        cam_pos: np.ndarray,
        points_cam: np.ndarray,
        visible_world_pts: np.ndarray,
        uv: np.ndarray,
        uv_clean: np.ndarray | None = None,
    ) -> None:
        """
        Log per-frame observation data: visible landmarks and their projections.

        Args:
            step:               integer frame index
            cam_pos:            (3,) camera position in world frame
            points_cam:         (M, 3) visible landmark positions in camera (RDF) frame
            visible_world_pts:  (M, 3) world-frame positions of visible landmarks
            uv:                 (M, 2) observed pixel coordinates of visible landmarks
            uv_clean:           (M, 2) ideal pixel coordinates before measurement noise
        """

    def log_metrics(self, metrics: dict) -> None:
        """
        Log computed metrics for display.  Optional — default is a no-op.

        Args:
            metrics: dict as returned by compute_metrics()
        """

    @abstractmethod
    def finalize(self, save_path: str | None = None) -> None:
        """
        Called after all steps have been logged.

        Args:
            save_path: optional path to persist the recording.
                       Matplotlib: save figure as image.
                       Rerun: save .rrd file.
        """
