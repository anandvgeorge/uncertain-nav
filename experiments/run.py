import argparse
from pathlib import Path

from utils.config import load_config

# phase entrypoints
from experiments.phase0 import run as run_phase0

DEFAULT_CFG = Path(__file__).parent.parent / "configs" / "phase0" / "default_config.yaml"

def main():
    parser = argparse.ArgumentParser(description="UncertainNav experiment runner")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=str(DEFAULT_CFG),
        help="Path to YAML config"
    )

    args = parser.parse_args()
    cfg = load_config(args.config)

    # strict requirement: phase must be defined
    assert "phase" in cfg, "Config must define 'phase'"

    phase = cfg["phase"]

    if phase == 0:
        run_phase0(cfg)

    elif phase == 1:
        pass

    else:
        raise ValueError(f"Unsupported phase: {phase}")


if __name__ == "__main__":
    main()
