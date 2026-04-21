import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from viz.backends.base import Backend

# Body-to-camera rotation: maps body frame (X=forward, Y=left, Z=up)
# to camera RDF frame (X=right, Y=down, Z=optical).
_R_BASE = np.array([[0, -1,  0],
                    [0,  0, -1],
                    [1,  0,  0]], dtype=float)


class MatplotlibBackend(Backend):
    """
    Static matplotlib backend.

    Accumulates all logged data and renders a single 3D figure on finalize().
    No temporal concept — the final state of each layer is shown.

    Camera is drawn as a simple frustum wireframe computed from R, t, and K.
    """

    def __init__(self):
        self._landmarks = None
        self._positions = []    # list of (3,) arrays, one per step
        self._last_R = None
        self._last_t = None

        # Intrinsics used for frustum drawing (set externally by SceneVisualizer)
        self.K = None
        self.img_width = 640
        self.img_height = 480
        self.frustum_depth = 1.0

    # ------------------------------------------------------------------
    # Backend protocol
    # ------------------------------------------------------------------

    def log_static_landmarks(self, points: np.ndarray) -> None:
        self._landmarks = np.asarray(points)

    def log_trajectory_step(
        self,
        step: int,
        positions_so_far: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
    ) -> None:
        self._positions = list(positions_so_far)
        self._last_R = R
        self._last_t = t

    def finalize(self, save_path=None) -> None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        all_points = []

        # World axes at origin
        origin = np.zeros(3)
        ax.quiver(*origin, 1, 0, 0, length=0.5, color="red",   label="X_world")
        ax.quiver(*origin, 0, 1, 0, length=0.5, color="green", label="Y_world")
        ax.quiver(*origin, 0, 0, 1, length=0.5, color="blue",  label="Z_world")

        # Landmarks
        if self._landmarks is not None:
            ax.scatter(
                self._landmarks[:, 0],
                self._landmarks[:, 1],
                self._landmarks[:, 2],
                c="steelblue", s=5, label="landmarks",
            )
            all_points.append(self._landmarks)

        # Trajectory path
        if self._positions:
            path = np.array(self._positions)
            ax.plot(path[:, 0], path[:, 1], path[:, 2],
                    color="orange", linewidth=2, label="trajectory")
            ax.scatter(*path[0],  color="green", s=60, zorder=5, label="start")
            ax.scatter(*path[-1], color="red",   s=60, zorder=5, label="end")
            all_points.append(path)

        # Camera axes and frustum at final pose
        if self._last_R is not None and self._last_t is not None:
            R, t = self._last_R, self._last_t
            # R is body-to-world; convert to cam-to-world for display.
            R_cw = R @ _R_BASE.T  # columns: cam X/Y/Z in world
            d = 0.4
            ax.quiver(*t, *R_cw[:, 0], length=d, color="red",   normalize=True)
            ax.quiver(*t, *R_cw[:, 1], length=d, color="green", normalize=True)
            ax.quiver(*t, *R_cw[:, 2], length=d, color="blue",  normalize=True, label="cam Z (fwd)")

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.legend(fontsize=8)

        if all_points:
            pts = np.vstack(all_points)
            mins, maxs = pts.min(axis=0), pts.max(axis=0)
            center = (mins + maxs) / 2
            half = (maxs - mins).max() / 2 or 1.0
            ax.set_xlim(center[0] - half, center[0] + half)
            ax.set_ylim(center[1] - half, center[1] + half)
            ax.set_zlim(center[2] - half, center[2] + half)

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        else:
            plt.show()

    