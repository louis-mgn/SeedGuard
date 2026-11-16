# SeedGuard
A Scalable, Secure and Usable System for SeedRobustness Evaluation of Deep Learning Pipelines

## Setup

Requires Python 3.14 or newer and [Poetry](https://python-poetry.org/).

```bash
poetry install
```

Turn on the git hooks once per clone:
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

Start the API from the project root:

```bash
poetry run python -m src.api.main config.yaml --adaptive --min-seeds 2 --batch-size 2
poetry run python -m src.api.main
```

The API listens on `http://127.0.0.1:8000`. Interactive endpoint documentation
is available at `http://127.0.0.1:8000/docs`.

By default, config is set to `config.yaml`.
It picks the adapter, backbone, dataset, seeds, metrics and hyperparameters.

The dummy adapter ignores `dataset` and uses generated data.

Results of a run are saved in `results/<config name>/`, one JSON file per training seed.

The additional arguments are temporary, should be included either in the adapter or the YAML input file

## Run tests

```bash
# to run all tests
poetry run python -m pytest tests/ -v

# to run specific test examples
poetry run python -m unittest tests.test_dummy_adapter -v
poetry run python -m unittest tests.test_scheduler -v
```

## Run a single job
Run a single job (one training seed), for example inside a container:
```bash
poetry run python -m runner.run tests/dummy_linear.yaml --train-seed 1 --out results/seed1.json
```

For the poetry setup
```bash
poetry run python -m src.api.main tests/dummy_linear.yaml
```


Otherwise :
It trains with that one seed, evaluates with every inference seed and writes the result to the `--out` file. It exits with code 1 if the job failed.

## Run a job with alternative configs
You can run the solution with a different or custom made config file, the default is `config.yaml`
```bash
poetry run python -m src.api.main YOUR_CONFIG.yaml
```


## Dashboard

```bash
poetry run python -m streamlit run dashboard/app.py
```

It opens in the browser and shows the results saved in `results/`. Run it from the project root.

## Poetry

The pre-commit hook uses Poetry to check Python syntax and run the unit tests. The commit-msg hook enforces Conventional Commit subjects, such as `feat(metrics): add precision`. The pre-push hook blocks pushes directly to `main`; push to a feature branch and open a pull request instead. The hooks only run after you turn them on (see Setup).

Git hooks run locally and can be bypassed, so configure `main` as a protected branch on the remote host to enforce this rule for everyone.

## Require Pre-commit Checks on GitHub

The `Pre-commit checks` workflow runs the same syntax and unit-test checks on pull requests targeting `main`. To prevent merging changes that fail these checks, configure GitHub branch protection or a ruleset for `main` and require the `Run pre-commit hooks` status check. Keep direct pushes to `main` restricted as well.
