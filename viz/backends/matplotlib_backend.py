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

        # Per-frame observation data accumulated for 2D image plane subplot
        self._obs_frames = []   # list of (step, uv: (M,2))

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

    def log_frame_observations(
        self,
        step: int,
        cam_pos: np.ndarray,
        points_cam: np.ndarray,
        visible_world_pts: np.ndarray,
        uv: np.ndarray,
    ) -> None:
        self._obs_frames.append((step, uv))

    def finalize(self, save_path=None) -> None:
        has_obs = bool(self._obs_frames)
        if has_obs:
            fig = plt.figure(figsize=(14, 6))
            ax = fig.add_subplot(121, projection="3d")
            ax2d = fig.add_subplot(122)
        else:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
            ax2d = None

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

        # 2D image plane — all frames overlaid, colour-coded by frame index
        if ax2d is not None:
            n_frames = len(self._obs_frames)
            cmap = plt.cm.plasma
            for step, uv in self._obs_frames:
                color = cmap(step / max(n_frames - 1, 1))
                ax2d.scatter(uv[:, 0], uv[:, 1], s=10, color=color, alpha=0.7)

            ax2d.set_xlim(0, self.img_width)
            ax2d.set_ylim(self.img_height, 0)   # v-axis points down
            ax2d.set_aspect("equal")
            ax2d.set_xlabel("u (px)")
            ax2d.set_ylabel("v (px)")
            ax2d.set_title("Image plane  (early=dark → late=bright)")
            ax2d.grid(True, linewidth=0.4, alpha=0.5)

            sm = plt.cm.ScalarMappable(
                cmap=cmap, norm=plt.Normalize(vmin=0, vmax=max(n_frames - 1, 1))
            )
            fig.colorbar(sm, ax=ax2d, label="frame")

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        else:
            plt.show()

    