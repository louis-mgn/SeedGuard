# SeedGuard
A Scalable, Secure and Usable System for SeedRobustness Evaluation of Deep Learning Pipelines

## Setup

```bash
poetry install
```

### Set up Git hooks

Enable the pre-commit and commit-msg hooks:

```bash
poetry run pre-commit install
```

`pre-commit` is already declared in `pyproject.toml`. If you are adding it to another project, add it as a development dependency with:

```bash
poetry add --dev pre-commit
```

The configured pre-commit hook checks staged files. The commit-msg hook enforces Conventional Commit subjects, such as `feat(metrics): add precision`.

## Run

For the version with the dummy version (linear regression)
```bash
python3 -m src.api.main tests/dummy_linear.yaml
```

Otherwise :
```bash
PYTHONPATH=src python -m runner.run
```

By default this uses `config.yaml` in the SeedGuard folder. To use another config file, pass its path: `PYTHONPATH=src python -m runner.run YOUR_config.yaml`.

`config.yaml` picks the adapter, seeds and metrics.
Current state runner (21.10.2026) trains one model per training seed and evaluates it with every inference seed.

Results of runner are saved in `results/<config name>/`, one JSON file per training seed.ain
