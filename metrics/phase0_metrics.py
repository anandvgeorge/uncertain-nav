from metrics.aggregation import aggregate_per_frame, aggregate_pairwise
from metrics.geometry import depth_stats, ray_spread, visibility_count
from metrics.temporal import pixel_displacement, parallax

def compute_metrics(frames):
    """Compute all metrics for a given sequence of frames."""
    return {
        "geometric": {
            "depth_stats": aggregate_per_frame(frames, depth_stats),
            "ray_spread": aggregate_per_frame(frames, ray_spread),
            "visibility_count": aggregate_per_frame(frames, visibility_count),
        },
        "temporal": {
            "pixel_displacement": aggregate_pairwise(frames, pixel_displacement),
            "parallax": aggregate_pairwise(frames, parallax),
        }
    }
