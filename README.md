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

Experiments can be run with YAML configurations file defined in the `configs/` directory. By default, it runs with `configs/phase0/default_config.yaml`. See the [Experiments](experiments/README.md) section for details.
```bash
uv run python -m experiments.run
uv run python -m experiments.run --config configs/phase0/default_config.yaml
```

Or activate the environment first:

```bash
source .venv/bin/activate
python -m experiments.run
python -m experiments.run --config configs/phase0/default_config.yaml
```
