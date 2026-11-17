# SeedGuard
A Scalable, Secure and Usable System for SeedRobustness Evaluation of Deep Learning Pipelines

## Setup

Requires Python 3.14 or newer and [Poetry](https://python-poetry.org/).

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

Experiments are now only started from dashboard.
(For the time being, drag and drop yaml files)

Results are saved in the db, so the database must be set up before you start the API (see [Database setup](#database-setup-first-time)).

Start the API and the dashboard
```bash
poetry run python -m src.api.main
```

```bash
poetry run python -m streamlit run dashboard/app.py
```

The API listens on `http://127.0.0.1:8000`. Interactive endpoint documentation
is available at `http://127.0.0.1:8000/docs`.

### How to Run an experiment for dummies

1. Open the **Runner** page of the dashboard.
2. Drop a YAML config into the upload box.
3. Click **Run experiment** button. After it is done, see the results on the **Results** page.

The dashboard sends the YAML file to `POST /experiment/run` The API validates the config before running it and answers with an error message if it is invalid or of there is an issue with an API.

## Database setup (first time)

SeedGuard uses a PostgreSQL database on Azure. The password must be set once per terminal.

1. Ask the team for the database password.
2. In the terminal where you start the API, set the password:

   ```bash
   read -s SEEDGUARD_DB_PASSWORD && export SEEDGUARD_DB_PASSWORD
   ```

3. Check that the connection works:

   ```bash
   poetry run python -c "from src.db import connect; connect().close()"
   ```

   It prints nothing when the connection works. If it fails, you get an error message.


The password only lasts for that terminal window, so repeat step 2 in every new terminal.


## Run tests

```bash
# to run all tests
poetry run python -m pytest tests/ -v

# to run specific test examples
poetry run python -m unittest tests.test_dummy_adapter -v
poetry run python -m unittest tests.test_scheduler -v
```

## Dashboard

The dashboard has two pages. **Runner** starts an experiment and **Results** shows the seed matrix and stability of every experiment saved in the database.
(for now - we aim to have a db for that eventually)

## Poetry

The pre-commit hook uses Poetry to check Python syntax and run the unit tests. The commit-msg hook enforces Conventional Commit subjects, such as `feat(metrics): add precision`. The pre-push hook blocks pushes directly to `main`; push to a feature branch and open a pull request instead. The hooks only run after you turn them on (see Setup).

Git hooks run locally and can be bypassed, so configure `main` as a protected branch on the remote host to enforce this rule for everyone.

## Require Pre-commit Checks on GitHub

The `Pre-commit checks` workflow runs the same syntax and unit-test checks on pull requests targeting `main`. To prevent merging changes that fail these checks, configure GitHub branch protection or a ruleset for `main` and require the `Run pre-commit hooks` status check. Keep direct pushes to `main` restricted as well.

### Config format EXAMPLE

The config picks the following:
adapter, backbone, dataset, seeds, metrics and hyperparameters:

```yaml
adapter: dummy
backbone: linear
dataset: synthetic
hyperparameters:
  learning_rate: 0.05
  epochs: 20
seeds:
  train: [1, 2, 3]
  infer: [1, 2, 3]
metrics: [mse, r2]
```
(this is the orriginal config.yaml)
