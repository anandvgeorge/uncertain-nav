import numpy as np

from viz.backends.base import Backend

# Body-to-camera rotation: maps body frame (X=forward, Y=left, Z=up)
# to camera RDF frame (X=right, Y=down, Z=optical).
# At euler=(0,0,0) the camera looks along world +X.
_R_BASE = np.array([[0, -1,  0],
                    [0,  0, -1],
                    [1,  0,  0]], dtype=float)


class RerunBackend(Backend):
    """
    Rerun backend — logs scene data as a temporal recording.

    Each trajectory step is logged as a separate frame on the "frame" timeline,
    allowing interactive scrubbing in the Rerun viewer.

    Entity layout:
        world/                      ViewCoordinates.RIGHT_HAND_Z_UP  (static)
          landmarks                 Points3D                          (static)
          trajectory                LineStrips3D                      (per frame, grows)
          camera                    Transform3D                       (per frame)
          camera/intrinsics         Pinhole                           (static or per frame)
          camera/rays               Arrows3D                          (per frame)

    Requires: rerun-sdk  (`uv add rerun-sdk`)
    """

    def __init__(self, app_id: str = "uncertain-nav", spawn: bool = True):
        try:
            import rerun as rr
        except ImportError:
            raise ImportError(
                "rerun-sdk is required for the Rerun backend.\n"
                "Install it with:  uv add rerun-sdk"
            )

        self._rr = rr
        self._app_id = app_id

        rr.init(app_id)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

        if spawn:
            rr.spawn()

        # Intrinsics — set externally by SceneVisualizer before render()
        self.K = None
        self.img_width = 640
        self.img_height = 480

        # Per-landmark 2D trail history: bytes(world_pt) -> list of (2,) uv arrays
        self._uv_trails: dict[bytes, list[np.ndarray]] = {}

    # ------------------------------------------------------------------
    # Backend protocol
    # ------------------------------------------------------------------

    def log_static_landmarks(self, points: np.ndarray) -> None:
        rr = self._rr
        rr.log(
            "world/landmarks",
            rr.Points3D(points, colors=[70, 130, 180], radii=0.05),
            static=True,
        )
        # World coordinate axes — drawn once at the origin
        rr.log(
            "world/axes",
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],  # X=red Y=green Z=blue
                radii=0.02,
                labels=["X", "Y", "Z"],
            ),
            static=True,
        )

    def log_trajectory_step(
        self,
        step: int,
        positions_so_far: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
    ) -> None:
        rr = self._rr

        rr.set_time("frame", sequence=step)

        # Growing trajectory path
        rr.log(
            "world/trajectory",
            rr.LineStrips3D([positions_so_far], colors=[[255, 165, 0]], radii=0.02),
        )

        # R is body-to-world (body X = forward). Convert to cam-to-world for Rerun:
        # R_cw = R_body_to_world @ R_BASE^T  (body X -> cam Z, body -Y -> cam X, body -Z -> cam Y)
        R_cw = R @ _R_BASE.T
        rr.log(
            "world/camera",
            rr.Transform3D(translation=t, mat3x3=R_cw),
        )

        # Camera axes as arrows in camera-local space.
        # Rerun applies the parent world/camera Transform3D automatically.
        # RDF: X=right(red), Y=down(green), Z=optical/forward(blue).
        axis_len = 0.5
        rr.log(
            "world/camera/axes",
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=np.eye(3) * axis_len,
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            ),
        )

        # Camera intrinsics — draws the frustum automatically in the viewer
        if self.K is not None:
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]
            rr.log(
                "world/camera/intrinsics",
                rr.Pinhole(
                    focal_length=[fx, fy],
                    principal_point=[cx, cy],
                    width=self.img_width,
                    height=self.img_height,
                    camera_xyz=rr.ViewCoordinates.RDF,
                ),
            )

    def log_frame_observations(
        self,
        step: int,
        cam_pos: np.ndarray,
        points_cam: np.ndarray,
        visible_world_pts: np.ndarray,
        uv: np.ndarray,
        uv_clean: np.ndarray | None = None,
    ) -> None:
        rr = self._rr
        rr.set_time("frame", sequence=step)
        if uv_clean is None:
            uv_clean = uv

        if len(visible_world_pts) > 0:
            # Rays: arrows from camera center to each visible landmark
            origins = np.zeros((len(points_cam), 3))
            vectors = points_cam
            rr.log(
                "world/camera/rays",
                rr.Arrows3D(
                    origins=origins,
                    vectors=vectors,
                    colors=[200, 200, 50],
                    radii=0.01,
                ),
            )

            # Visible landmarks highlighted in the 3D world
            rr.log(
                "world/visible_landmarks",
                rr.Points3D(visible_world_pts, colors=[255, 140, 0], radii=0.08),
            )

            # 2D projected points — logged under the Pinhole entity so Rerun
            # renders them inside the camera image panel automatically.
            rr.log(
                "world/camera/intrinsics/points_clean",
                rr.Points2D(uv_clean, colors=[70, 130, 180], radii=2.0),
            )
            rr.log(
                "world/camera/intrinsics/points_noisy",
                rr.Points2D(uv, colors=[255, 140, 0], radii=3.0),
            )
            rr.log(
                "world/camera/intrinsics/noise_vectors",
                rr.LineStrips2D(
                    [np.array([clean_pt, noisy_pt]) for clean_pt, noisy_pt in zip(uv_clean, uv)],
                    colors=[160, 160, 160, 120],
                    radii=0.5,
                ),
            )

            # Update per-landmark trails using world position as a stable key
            for i, world_pt in enumerate(visible_world_pts):
                key = world_pt.tobytes()
                if key not in self._uv_trails:
                    self._uv_trails[key] = []
                self._uv_trails[key].append(uv[i])
        else:
            rr.log("world/camera/rays", rr.Clear(recursive=False))
            rr.log("world/visible_landmarks", rr.Clear(recursive=False))
            rr.log("world/camera/intrinsics/points_clean", rr.Clear(recursive=False))
            rr.log("world/camera/intrinsics/points_noisy", rr.Clear(recursive=False))
            rr.log("world/camera/intrinsics/noise_vectors", rr.Clear(recursive=False))

        # Growing 2D trails with temporal glow — each trail is split into
        # individual 2-point segments so each segment can carry its own colour.
        # Oldest segment: dim amber, nearly transparent.
        # Newest segment: bright white-yellow, fully opaque.
        seg_strips: list[np.ndarray] = []
        seg_colors: list[list[int]] = []
        seg_radii: list[float] = []

        for trail_pts in self._uv_trails.values():
            if len(trail_pts) < 2:
                continue
            pts = np.array(trail_pts)   # (n, 2)
            n_segs = len(pts) - 1
            for i in range(n_segs):
                age = i / n_segs        # 0 = oldest segment, approaches 1 for newest
                alpha  = int(20 + 235 * age)           # 20 → 255  (fade in)
                red    = 255
                green  = int(140 + 115 * age)          # 140 → 255 (amber → white)
                blue   = int(50  + 205 * age)          # 50  → 255 (amber → white)
                radius = 0.8 + 1.6 * age               # thin old, thick new
                seg_strips.append(pts[i : i + 2])
                seg_colors.append([red, green, blue, alpha])
                seg_radii.append(radius)

        if seg_strips:
            rr.log(
                "world/camera/intrinsics/trails",
                rr.LineStrips2D(seg_strips, colors=seg_colors, radii=seg_radii),
            )

    def log_metrics(self, metrics: dict) -> None:
        """
        Log all metrics as Rerun Scalar time-series on the 'frame' timeline.

        Each entry appears as a separate time-series plot in the Rerun viewer
        under the 'metrics/' entity tree.  Summary stats are logged as a static
        TextDocument under 'metrics/summary'.
        """
        rr = self._rr

        # --- geometric (per-frame) ----------------------------------------
        for entry in metrics["geometric"]["depth_stats"]:
            rr.set_time("frame", sequence=entry["t"])
            rr.log("metrics/depth_mean", rr.Scalars(entry["value"]["mean"]))
            rr.log("metrics/depth_std",  rr.Scalars(entry["value"]["std"]))

        for entry in metrics["geometric"]["ray_spread"]:
            rr.set_time("frame", sequence=entry["t"])
            rr.log("metrics/ray_spread_deg", rr.Scalars(np.degrees(entry["value"])))

        for entry in metrics["geometric"]["visibility_count"]:
            rr.set_time("frame", sequence=entry["t"])
            rr.log("metrics/visibility_count", rr.Scalars(entry["value"]))

        # --- temporal (pairwise — log at t0) --------------------------------
        for entry in metrics["temporal"]["parallax"]:
            rr.set_time("frame", sequence=entry["t0"])
            rr.log("metrics/parallax_deg", rr.Scalars(np.degrees(entry["value"])))

        for entry in metrics["temporal"]["pixel_displacement"]:
            rr.set_time("frame", sequence=entry["t0"])
            rr.log("metrics/pixel_displacement", rr.Scalars(entry["value"]))

        # --- summary stats (static text document) ---------------------------
        par_v    = [e["value"] for e in metrics["temporal"]["parallax"]]
        pix_v    = [e["value"] for e in metrics["temporal"]["pixel_displacement"]]
        spread_v = [e["value"] for e in metrics["geometric"]["ray_spread"]]
        vis_v    = [e["value"] for e in metrics["geometric"]["visibility_count"]]

        mean_par = float(np.degrees(np.mean(par_v)))    if par_v    else float("nan")
        mean_pix = float(np.mean(pix_v))                if pix_v    else float("nan")
        mean_rs  = float(np.degrees(np.mean(spread_v))) if spread_v else float("nan")
        avg_vis  = float(np.mean(vis_v))                if vis_v    else float("nan")

        summary = (
            "## Sequence Summary\n\n"
            f"| metric | value |\n"
            f"|---|---|\n"
            f"| mean_parallax_over_sequence | {mean_par:.4f}° |\n"
            f"| mean_pixel_disp_over_sequence | {mean_pix:.3f} px |\n"
            f"| mean_ray_spread | {mean_rs:.4f}° |\n"
            f"| avg_visibility | {avg_vis:.1f} landmarks |\n"
        )
        rr.log(
            "metrics/summary",
            rr.TextDocument(summary, media_type=rr.MediaType.MARKDOWN),
            static=True,
        )

    def finalize(self, save_path: str | None = None) -> None:
        if save_path is not None:
            self._rr.save(save_path)
