## Experiments

Orchestrates end-to-end runs for specific scenarios and development phases.

Single entry point:
```
python -m experiments.run --config <config_path>
```
---

### Phase 0

Purpose:
- expose projection and motion structure.
- identify degeneracy conditions.

Pipeline: Config --> Simulation --> Frames --> Visualization

**Running Scenarios**

All scenarios are defined in the `configs/phase0/` directory.

Examples:

```
python -m experiments.run --config configs/phase0/pure_rotation.yaml
python -m experiments.run --config configs/phase0/forward_motion.yaml
python -m experiments.run --config configs/phase0/lateral_motion.yaml
python -m experiments.run --config configs/phase0/planar_degeneracy.yaml
```

**Expected Observations**

| Scenario | Observations | Interpretation |
|---|---|---|
| Pure Rotation | pixel motion present | **parallax ≈ 0** |
| Forward Motion | small pixel displacement near center | **low parallax** |
| Lateral Motion | large, uniform pixel displacement | **high parallax** |
| Planar Degeneracy | motion present, structure ambiguous | depth not uniquely constrained |
