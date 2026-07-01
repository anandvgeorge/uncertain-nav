import numpy as np

from viz.backends.base import Backend


class SceneVisualizer:
    """
    Builder-pattern scene visualizer with swappable backends.

    Usage — static matplotlib render:
        viz = SceneVisualizer(backend="matplotlib")
        viz.add_landmarks(landmarks)
        viz.add_trajectory(trajectory.generate())
        viz.add_camera_intrinsics(K, width=640, height=480)
        viz.add_frames(frames)
        viz.render()

    Usage — Rerun temporal recording:
        viz = SceneVisualizer(backend="rerun", app_id="uncertain-nav")
        viz.add_landmarks(landmarks)
        viz.add_trajectory(trajectory.generate())
        viz.add_camera_intrinsics(K, width=640, height=480)
        viz.add_frames(frames)
        viz.render()
        viz.save("recording.rrd")   # optional

    Trajectory poses are list[(R, t)] where R is (3,3) and t is (3,).
    Camera intrinsics K is a (3,3) matrix.
    """

    def __init__(self, backend: str = "matplotlib", **backend_kwargs):
        self._backend: Backend = self._make_backend(backend, backend_kwargs)
        self._landmarks = None
        self._poses = None          # list[(R, t)]
        self._frames = None         # list[FrameMeasurement]
        self._K = None
        self._img_width = 640
        self._img_height = 480
        self._metrics = None

    # ------------------------------------------------------------------
    # Builder interface
    # ------------------------------------------------------------------

    def add_landmarks(self, points) -> "SceneVisualizer":
        self._landmarks = np.asarray(points)
        return self

    def add_trajectory(self, poses) -> "SceneVisualizer":
        """
        Args:
            poses: list[(R, t)] — each R is (3,3), t is (3,)
        """
        self._poses = list(poses)
        return self

    def add_frames(self, frames) -> "SceneVisualizer":
        """
        Args:
            frames: list[FrameMeasurement] from sim.measurement.generate_frames()
        """
        self._frames = list(frames)
        return self

    def add_camera_intrinsics(
        self, K, width: int = 640, height: int = 480
    ) -> "SceneVisualizer":
        """
        Args:
            K:      (3, 3) camera intrinsic matrix
            width:  image width in pixels
            height: image height in pixels
        """
        self._K = np.asarray(K)
        self._img_width = width
        self._img_height = height

        # Push intrinsics into the backend
        self._backend.K = self._K
        self._backend.img_width = self._img_width
        self._backend.img_height = self._img_height

        return self

    def add_metrics(self, metrics: dict) -> "SceneVisualizer":
        """
        Args:
            metrics: dict of computed metrics to display alongside the visualization
        """
        self._metrics = metrics
        return self

    def clear(self) -> "SceneVisualizer":
        self._landmarks = None
        self._poses = None
        self._frames = None
        self._K = None
        self._metrics = None
        return self

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self) -> None:
        """
        Execute the full rendering pipeline.

        - Logs landmarks as static (once).
        - Loops over trajectory poses, calling log_trajectory_step() per step.
          - For matplotlib: accumulates state; only the final call matters.
          - For Rerun: each step becomes a separate frame on the "frame" timeline.
        - If frames have been added via add_frames(), also logs per-frame
          observation data (visible landmark highlights, rays, 2D image plane).
        - Calls finalize() when done.
        """
        if self._landmarks is not None:
            self._backend.log_static_landmarks(self._landmarks)

        if self._poses is not None:
            positions = np.array([t for _, t in self._poses])
            for step, (R, t) in enumerate(self._poses):
                positions_so_far = positions[: step + 1]
                self._backend.log_trajectory_step(
                    step=step,
                    positions_so_far=positions_so_far,
                    R=R,
                    t=t,
                )
        elif self._landmarks is not None:
            # No trajectory — still need to trigger a step so finalize renders
            self._backend.log_trajectory_step(
                step=0,
                positions_so_far=np.empty((0, 3)),
                R=np.eye(3),
                t=np.zeros(3),
            )

        if self._frames is not None:
            assert self._landmarks is not None, (
                "add_landmarks() must be called before render() when frames are present"
            )
            for frame in self._frames:
                self._backend.log_frame_observations(
                    step=frame.step,
                    cam_pos=frame.t,
                    points_cam=frame.points_cam,
                    visible_world_pts=self._landmarks[frame.ids],
                    uv=frame.uv,
                    uv_clean=getattr(frame, "uv_clean", None),
                )

        if self._metrics is not None:
            self._backend.log_metrics(self._metrics)

        self._backend.finalize()

    def save(self, path: str) -> None:
        """
        Persist the recording.
        Rerun backend: saves a .rrd file (open with `rerun path.rrd`).
        Matplotlib backend: saves the figure as an image.
        """
        self._backend.finalize(save_path=path)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _make_backend(name: str, kwargs: dict) -> Backend:
        if name == "matplotlib":
            from viz.backends.matplotlib_backend import MatplotlibBackend
            return MatplotlibBackend(**kwargs)
        elif name == "rerun":
            from viz.backends.rerun_backend import RerunBackend
            return RerunBackend(**kwargs)
        else:
            raise ValueError(
                f"Unknown backend '{name}'. Choose 'matplotlib' or 'rerun'."
            )
