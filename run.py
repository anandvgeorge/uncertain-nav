import argparse
import yaml
from pathlib import Path

# ---- Import experiment modules ----
from experiments.phase0 import random_points, planar_case, corridor_case, rotation_case

# Map (phase, experiment) to module
EXPERIMENTS = {
    (0, "random"): random_points,
    (0, "planar"): planar_case,
    (0, "corridor"): corridor_case,
    (0, "rotation"): rotation_case,
}


# ---- Config utilities ----

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_component(name, category):
    path = Path("configs") / category / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{category} config '{name}' not found at {path}")
    return load_yaml(path)


def merge_configs(exp_cfg, landmarks_cfg, trajectory_cfg, camera_cfg):
    return {
        "phase": exp_cfg["phase"],
        "experiment": exp_cfg["experiment"],
        "landmarks": landmarks_cfg,
        "trajectory": trajectory_cfg,
        "camera": camera_cfg,
    }


# ---- Main runner ----

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True, help="Path to experiment config")

    # Optional overrides
    parser.add_argument("--landmarks", type=str)
    parser.add_argument("--trajectory", type=str)
    parser.add_argument("--camera", type=str)

    args = parser.parse_args()

    # Load experiment config
    exp_cfg = load_yaml(args.config)

    # Resolve component names (override if provided)
    landmarks_name = args.landmarks or exp_cfg["landmarks"]
    trajectory_name = args.trajectory or exp_cfg["trajectory"]
    camera_name = args.camera or exp_cfg["camera"]

    # Load component configs
    landmarks_cfg = load_component(landmarks_name, "landmarks")
    trajectory_cfg = load_component(trajectory_name, "trajectory")
    camera_cfg = load_component(camera_name, "camera")

    # Merge
    config = merge_configs(exp_cfg, landmarks_cfg, trajectory_cfg, camera_cfg)

    # Dispatch
    key = (config["phase"], config["experiment"])
    if key not in EXPERIMENTS:
        raise ValueError(f"Experiment {key} not registered")

    exp_module = EXPERIMENTS[key]
    exp_module.run(config)


if __name__ == "__main__":
    main()