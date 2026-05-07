# Phase 0 Analysis

## Objective

This phase validates the geometry pipeline under controlled, noise-free conditions.

The following components are established:
- landmark generation
- camera trajectory generation
- camera intrinsics
- frame-wise measurement generation
- geometric metric computation

This phase verifies:
- world-to-camera projection consistency
- geometric observability under different motion patterns
- metric behavior under controlled scenarios


## Assumptions

- Noise-free landmark observations
- Perfect landmark association across frames
- Static scene
- Known camera intrinsics
- Known camera trajectory


## Metrics

Below metrics are computed per frame:
- depth statistics (mean, standard deviation, minimum, maximum)
- ray spread

Below metrics are computed between consecutive frames:
- parallax - angular change between rays to common visible landmarks across frames
- pixel displacement - image motion magnitude of common visible landmarks


## Observability Insight

Image motion alone does not imply good geometric observability.

Pure rotational motion can produce significant pixel displacement without usable depth information, while planar scenes can exhibit parallax despite remaining geometrically degenerate.

## Experiments

| scenario | description | expected outcome | observations |
|---|---|---|---|
| Pure rotation | Camera rotates in place around its center | parallax ≈ 0 <br> pixel displacement > 0 | parallax ≈ 0 <br> pixel displacement > 0 |
| Forward motion | Camera moves straight forward | low parallax <br> moderate pixel displacement | parallax very low <br> pixel displacement moderate |
| Lateral motion | Camera moves sideways | high parallax <br> high pixel displacement | parallax high <br> pixel displacement high |
| Planar degeneracy | Camera moves parallel to a plane of landmarks while looking toward the plane | parallax present <br> depth variance collapses | parallax present <br> depth variance ≈ 0 |

---

## Scenario Analysis

**Pure Rotation**:
Parallax is approximately zero because the camera center does not translate, resulting in no translational baseline between frames. Pixel displacement is significant due to camera rotation, despite the absence of usable depth information.

**Forward Motion**:
Parallax is very low because the camera translation is aligned with the viewing direction, producing only small angular changes in landmark rays, especially for distant landmarks. Pixel displacement remains moderate as landmarks expand radially in the image during forward motion.

**Lateral Motion**:
Parallax is high because the camera moves perpendicular to the viewing direction, producing significant angular changes in landmark rays. Pixel displacement is also high as landmarks shift substantially across the image plane.

**Planar Degeneracy**:
Parallax is present because the camera undergoes translational motion relative to the landmarks. However, depth variance collapses because all landmarks lie on a single plane, making depth poorly observable despite the presence of image motion and angular change.


## Limitations

The current setup evaluates geometric behavior only. No uncertainty, feature extraction, tracking noise, temporal drift, or estimation backend is included at this stage.


## Conclusion

Phase 0 establishes a deterministic geometric simulation pipeline and validates expected observability behavior under controlled motion and scene configurations. These results form the baseline for future phases involving noisy measurements, estimation, uncertainty propagation, and active navigation.
