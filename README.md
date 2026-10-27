# SeedGuard
A Scalable, Secure and Usable System for SeedRobustness Evaluation of Deep Learning Pipelines

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

For the version with the dummy version (linear regression)
```bash
python3 -m src.api.main tests/dummy_linear.yaml
```

For the poetry setup 
```bash
poetry run python -m src.api.main tests/dummy_linear.yaml
```


Otherwise :
```bash
PYTHONPATH=src python -m runner.run
```

By default this uses `config.yaml` in the SeedGuard folder. To use another config file, pass its path: `PYTHONPATH=src python -m runner.run YOUR_config.yaml`.

`config.yaml` picks the adapter, seeds and metrics. 
Current state runner (21.10.2026) trains one model per training seed and evaluates it with every inference seed. 

Results of runner are saved in `results/<config name>/`, one JSON file per training seed.ain

Before each commit, install the project dependencies with `poetry install`. The pre-commit hook uses Poetry to check Python syntax and run the unit tests. The commit-msg hook enforces Conventional Commit subjects, such as `feat(metrics): add precision`. The pre-push hook blocks pushes directly to `main`; push to a feature branch and open a pull request instead.

Git hooks run locally and can be bypassed, so configure `main` as a protected branch on the remote host to enforce this rule for everyone.

## Require Pre-commit Checks on GitHub

The `Pre-commit checks` workflow runs the same syntax and unit-test checks on pull requests targeting `main`. To prevent merging changes that fail these checks, configure GitHub branch protection or a ruleset for `main` and require the `Run pre-commit hooks` status check. Keep direct pushes to `main` restricted as well.
