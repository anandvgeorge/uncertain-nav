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
        self._obs_frames = []   # list of (step, uv, uv_clean)

        # Metrics dict — set via log_metrics() before finalize()
        self._metrics = None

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

    def log_metrics(self, metrics: dict) -> None:
        self._metrics = metrics

    def log_frame_observations(
        self,
        step: int,
        cam_pos: np.ndarray,
        points_cam: np.ndarray,
        visible_world_pts: np.ndarray,
        uv: np.ndarray,
        uv_clean: np.ndarray | None = None,
    ) -> None:
        if uv_clean is None:
            uv_clean = uv
        self._obs_frames.append((step, uv, uv_clean))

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
            for idx, (step, uv, uv_clean) in enumerate(self._obs_frames):
                color = cmap(step / max(n_frames - 1, 1))
                clean_label = "clean projection" if idx == 0 else None
                noisy_label = "noisy measurement" if idx == 0 else None
                noise_label = "noise vector" if idx == 0 else None

                ax2d.scatter(
                    uv_clean[:, 0],
                    uv_clean[:, 1],
                    s=10,
                    color="steelblue",
                    alpha=0.35,
                    label=clean_label,
                )
                ax2d.scatter(
                    uv[:, 0],
                    uv[:, 1],
                    s=12,
                    color=color,
                    alpha=0.75,
                    label=noisy_label,
                )

                for clean_pt, noisy_pt in zip(uv_clean, uv):
                    ax2d.plot(
                        [clean_pt[0], noisy_pt[0]],
                        [clean_pt[1], noisy_pt[1]],
                        color="gray",
                        linewidth=0.4,
                        alpha=0.25,
                        label=noise_label,
                    )
                    noise_label = None

            ax2d.set_xlim(0, self.img_width)
            ax2d.set_ylim(self.img_height, 0)   # v-axis points down
            ax2d.set_aspect("equal")
            ax2d.set_xlabel("u (px)")
            ax2d.set_ylabel("v (px)")
            ax2d.set_title("Image plane observations")
            ax2d.grid(True, linewidth=0.4, alpha=0.5)
            ax2d.legend(fontsize=8, loc="upper right")

            sm = plt.cm.ScalarMappable(
                cmap=cmap, norm=plt.Normalize(vmin=0, vmax=max(n_frames - 1, 1))
            )
            fig.colorbar(sm, ax=ax2d, label="noisy frame color")

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        else:
            plt.show()

        if self._metrics is not None:
            self._render_metrics_figure(save_path)

    def _render_metrics_figure(self, save_path=None) -> None:
        """Render a separate 3×2 grid of metric time-series + summary stats."""
        from matplotlib.gridspec import GridSpec

        metrics = self._metrics
        fig = plt.figure(figsize=(12, 10))
        gs = GridSpec(
            4, 2, figure=fig,
            height_ratios=[1, 1, 1, 0.35],
            hspace=0.55, wspace=0.35,
        )

        ax_dm  = fig.add_subplot(gs[0, 0])  # depth_mean
        ax_ds  = fig.add_subplot(gs[0, 1])  # depth_std
        ax_rs  = fig.add_subplot(gs[1, 0])  # ray_spread
        ax_vis = fig.add_subplot(gs[1, 1])  # visibility_count
        ax_par = fig.add_subplot(gs[2, 0])  # parallax
        ax_pix = fig.add_subplot(gs[2, 1])  # pixel_displacement
        ax_st  = fig.add_subplot(gs[3, :])  # summary stats — full width

        # --- extract ---------------------------------------------------------
        depth_entries = metrics["geometric"]["depth_stats"]
        t_depth = [e["t"]              for e in depth_entries]
        d_mean  = [e["value"]["mean"]  for e in depth_entries]
        d_std   = [e["value"]["std"]   for e in depth_entries]

        spread_entries = metrics["geometric"]["ray_spread"]
        t_spread = [e["t"]                        for e in spread_entries]
        spread_v = [np.degrees(e["value"])        for e in spread_entries]

        vis_entries = metrics["geometric"]["visibility_count"]
        t_vis = [e["t"]     for e in vis_entries]
        vis_v = [e["value"] for e in vis_entries]

        par_entries = metrics["temporal"]["parallax"]
        t_par = [e["t0"]                   for e in par_entries]
        par_v = [np.degrees(e["value"])    for e in par_entries]

        pix_entries = metrics["temporal"]["pixel_displacement"]
        t_pix = [e["t0"]    for e in pix_entries]
        pix_v = [e["value"] for e in pix_entries]

        # --- helper ----------------------------------------------------------
        def _plot(ax, t, v, title, ylabel):
            ax.plot(t, v, marker="o", markersize=3, linewidth=1.5, color="steelblue")
            ax.set_title(title, fontsize=9, fontweight="bold")
            ax.set_xlabel("frame index", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.grid(True, linewidth=0.4, alpha=0.5)
            ax.tick_params(labelsize=8)

        # --- plots -----------------------------------------------------------
        _plot(ax_dm,  t_depth,  d_mean,   "depth_mean",         "depth mean (m)")
        _plot(ax_ds,  t_depth,  d_std,    "depth_std",          "depth std (m)")
        _plot(ax_rs,  t_spread, spread_v, "ray_spread",         "ray spread (deg)")
        _plot(ax_vis, t_vis,    vis_v,    "visibility_count",   "visible landmarks")
        _plot(ax_par, t_par,    par_v,    "parallax",           "parallax (deg)")
        _plot(ax_pix, t_pix,    pix_v,    "pixel_displacement", "pixel disp (px)")

        # --- summary stats ---------------------------------------------------
        mean_par = float(np.mean(par_v))    if par_v    else float("nan")
        mean_pix = float(np.mean(pix_v))    if pix_v    else float("nan")
        mean_rs  = float(np.mean(spread_v)) if spread_v else float("nan")
        avg_vis  = float(np.mean(vis_v))    if vis_v    else float("nan")

        stats_text = (
            f"mean_parallax_over_sequence: {mean_par:.4f}°   |   "
            f"mean_pixel_disp_over_sequence: {mean_pix:.3f} px   |   "
            f"mean_ray_spread: {mean_rs:.4f}°   |   "
            f"avg_visibility: {avg_vis:.1f} landmarks"
        )
        ax_st.axis("off")
        ax_st.text(
            0.5, 0.5, stats_text,
            ha="center", va="center", fontsize=9,
            transform=ax_st.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffde7", edgecolor="#aaaaaa"),
        )

        fig.suptitle("Metrics over Trajectory", fontsize=12, fontweight="bold")

        if save_path:
            stem = save_path.rsplit(".", 1)
            metrics_path = f"{stem[0]}_metrics.{stem[1]}" if len(stem) == 2 else f"{save_path}_metrics.png"
            fig.savefig(metrics_path, dpi=150, bbox_inches="tight")
        else:
            plt.show()
