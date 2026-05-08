## Configurations

Defines reproducible scenario parameters (environment, motion, sensor settings).

Each config specifies:
- scene (landmarks)
- motion (trajectory)
- camera (intrinsics)
- visualization settings

Configs must be **self-contained** and deterministic (seeded).

### Phase 0 - Geometry Scenarios

Below are the design constraints.

- No noise in Phase 0.
- No estimator assumptions.
- Configs must not encode results, only inputs.

The following are the available scenarios.

| Name | Description | Purpose |
|---|---|---|
| Default | Full config template | Reference for all parameters |
| Pure Rotation | Camera rotates in place | Tests: zero parallax condition |
| Forward Motion | Motion aligned with viewing direction | Tests: weak parallax / poor depth observability |
| Lateral Motion | Motion perpendicular to viewing direction | Tests: strong parallax / well-conditioned geometry |
| Planar Degeneracy | Landmarks lie on a plane | Tests: structural ambiguity (homography degeneracy) |
