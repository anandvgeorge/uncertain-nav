## Visualization

Renders states, measurements, and diagnostics for inspection and analysis.

### Architecture

The visualization layer is built around `SceneVisualizer`, a builder-pattern class that accepts scene data via `add_*` methods and delegates rendering to a swappable backend.

```
SceneVisualizer
    .add_landmarks(points)
    .add_trajectory(poses)
    .add_frames(frames)
    .add_camera_intrinsics(K, width, height)
    .add_metrics(metrics)
    .render()
```

Backends implement the `Backend` protocol in `viz/backends/base.py`. The backend is chosen at construction time and never changes at runtime.

### Backends

| Backend | Use case | Dependency |
|---|---|---|
| `"matplotlib"` | Static single-frame renders, saved figures | none (always available) |
| `"rerun"` | Temporal step-by-step camera walk, interactive scrubbing | `rerun-sdk` |

**Switching backends** requires only one line change:
```python
viz = SceneVisualizer(backend="matplotlib")   # static
viz = SceneVisualizer(backend="rerun")        # temporal
```

---

### Layer data contracts

| Layer | Method | Data | Renders as | Phase |
|---|---|---|---|---|
| Landmarks | `add_landmarks` | `(N, 3)` world-frame positions | scatter points | 0 |
| Trajectory | `add_trajectory` | `list[(R, t)]` — R=(3,3), t=(3,) | path line + camera axes | 0 |
| Camera intrinsics | `add_camera_intrinsics` | K=(3,3), width, height | frustum shape | 0 |
| Measurement Frames | `add_frames` | list of `FrameMeasurements` (see [measurement.py](../sim/measurement.py)) | Image frame, rays, visible landmarks etc. | 0 |
| Metrics | `add_metrics` | dict of computed metrics (see [aggregation.py](../metrics/aggregation.py)) | Text, plots, etc. | 0 |


### Adding a new backend

1. Create `viz/backends/my_backend.py` implementing `Backend` from `viz/backends/base.py`
2. Add a branch in `SceneVisualizer._make_backend()` in `viz/scene.py`
3. Existing experiment code requires no changes
