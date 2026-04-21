# UncertainNav

A minimal, from-scratch framework for constructing and analyzing uncertainty in visual-inertial systems, progressing from geometric fundamentals to belief-space trajectory planning and uncertainty-aware control through reproducible, phase-wise experiments.

See the [roadmap](docs/roadmap.md) for phase-wise plan.

## Setup

Requires [uv](https://github.com/astral-sh/uv). Install it once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, from the project root:

```bash
uv sync
```

This creates `.venv/` and installs all dependencies at the exact versions specified in `uv.lock`.

## Running experiments

```bash
uv run python -m experiments.phase0.random_points
```

Or activate the environment first:

```bash
source .venv/bin/activate
python -m experiments.phase0.random_points
```
