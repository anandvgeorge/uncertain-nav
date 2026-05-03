import yaml
from pathlib import Path


def load_config(path: str | Path) -> dict:
    """Load a YAML config file and return as a plain dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)
