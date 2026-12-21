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

Results are saved in Azure Postgres, so the database must be set up before you start the API (see [Database setup](#database-setup)).

Create a `.env` file in the repo root:

```
SEEDGUARD_DB_PASSWORD=<ask the team>
SEEDGUARD_AGENT_TOKEN=<random token>
```

### API + agent + dashboard

Three processes. From the repo root on Windows (PowerShell):

**1. API** (talks to Azure DB):

```powershell
$env:PYTHONPATH = "."
poetry run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

**2. Agent** (leases experiments and trains; keep this running):

```powershell
$env:PYTHONPATH = "."
Get-Content .env | Where-Object { $_ -match '^SEEDGUARD_AGENT_TOKEN=' } | ForEach-Object {
  Set-Item Env:SEEDGUARD_AGENT_TOKEN ($_ -replace '^SEEDGUARD_AGENT_TOKEN=','')
}
poetry run python -m agent.slurm_agent `
  --api http://127.0.0.1:8000 `
  --token $env:SEEDGUARD_AGENT_TOKEN `
  --agent-id <your-agent-id> `
  --backend local `
  --workdir artifacts/agent-runs `
  --adapters dummy
```

**3. Dashboard**:

```powershell
$env:PYTHONPATH = "."
poetry run python -m streamlit run dashboard/app.py
```

API docs: http://127.0.0.1:8000/docs · Dashboard: http://localhost:8501

### How to run a dummy experiment (dashboard)

1. Open **Runner**.
2. Upload **`tests/dummy_linear.yaml`** (this is the config file to drop in).
3. Pick the metrics and click **Run experiment**. The agent (terminal 2) must be running or status stays `queued`.
4. Open **Results**, pick the experiment, click **Refresh** if needed.

For training runs, the optional **Checkpoint name** field creates readable
checkpoint IDs such as `checkpoint_sentiment_7` for train seed `7`. Leave it
blank to keep the default content-hash IDs. The content hash remains recorded
for integrity and duplicate-model detection.

Full architecture and lab notes: [documentation/option2-guide.md](documentation/option2-guide.md).

### Ledger signing and timestamp checkpoints

The private GitHub repository stores signed ledger-head manifests and their
OpenTimestamps proofs under `ledger-checkpoints/`. The workflow runs every 12
hours and is also dispatched after cancellation, terminal completion, or lease
recovery. The workflow commits checkpoint artifacts only; those commits do not
deploy the API.

Generate a signing key locally:

```bash
poetry run python scripts/generate_ledger_signing_key.py
```

The script prints a base64 private-key value and a public key. Add the private
value to Azure Key Vault as a **secret** (not as a Key Vault cryptographic key):

```bash
az keyvault secret set \
  --vault-name <vault-name> \
  --name seedguard-ledger-signing-key \
  --value '<base64-private-key>'
```

Do not commit the private key. The checkpoint workflow authenticates to Azure
with GitHub Actions OIDC, retrieves the Key Vault secret at runtime, and uses
it to sign the manifest. Configure these GitHub repository variables:
`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, and
`SEEDGUARD_KEY_VAULT_NAME`. The default Key Vault secret name is
`seedguard-ledger-signing-key`; override it with
`SEEDGUARD_LEDGER_SIGNING_KEY_SECRET` if needed. Create a federated credential
for this repository's workflow identity and grant that identity the
**Key Vault Secrets User** role on the vault. No GitHub Actions secret is
needed for the signing key.

The workflow also needs `SEEDGUARD_DB_PASSWORD` as an Actions secret. Optional
database connection settings can be supplied as Actions secrets with the
matching `SEEDGUARD_DB_*` names.

For event-triggered checkpoints, configure the Azure API app setting
`SEEDGUARD_CHECKPOINT_GITHUB_TOKEN` with a fine-grained token limited to this
repository and the Actions write permission. The API uses it only to dispatch
the workflow; the workflow's built-in `GITHUB_TOKEN` writes checkpoint files.
`SEEDGUARD_CHECKPOINT_REPOSITORY` and `SEEDGUARD_CHECKPOINT_REF` default to
`louis-mgn/SeedGuard` and `main`.

The GitHub Actions runner must be able to connect to the configured PostgreSQL
host. If the database firewall blocks hosted runners, use an approved network
configuration or a self-hosted runner rather than opening database access
broadly. OpenTimestamps may initially create pending proofs; later workflow runs
attempt to upgrade them. Ledger verification is not part of this implementation.

### What remains to test (Azure / Slurm / ECR)

Already proven on a laptop: Azure DB + local API + local agent (`--backend local`) + dummy + dashboard queue.

| Still to do | Why |
|-------------|-----|
| **AI-Lab Step 4** | Same agent with `--backend slurm --image dummy=$HOME/dummy.sif` against an API URL the **lab can reach** (not `127.0.0.1`) |
| **Public / Azure-hosted API** | Needed so the login node can `POST`/`GET` the control plane |
| **Step 5 ECR** | Rebuild `ecr.sif`, apply Patch 7 on the lab, short smoke (`max_train_steps: 20`) through the same agent |

Example lab agent command (after API is reachable from the cluster):

```bash
export PYTHONPATH=.
export SEEDGUARD_AGENT_TOKEN=...
python -m agent.slurm_agent \
  --api https://<azure-or-public-api> \
  --token "$SEEDGUARD_AGENT_TOKEN" \
  --agent-id <your-agent-id> \
  --backend slurm \
  --image dummy=$HOME/dummy.sif \
  --workdir $HOME/sg-runs \
  --project-dir $HOME/SeedGuard \
  --adapters dummy \
  --once
```

## Database setup

SeedGuard uses a PostgreSQL database on Azure. The password must be set via .env

1. Ask the team for the database password.
2. Set `SEEDGUARD_DB_PASSWORD` in `.env` (see [Run](#run)).
3. Check that the connection works:

   ```bash
   poetry run python -c "from src.db import connect; connect().close()"
   ```

   It prints nothing when the connection works. If it fails, you get an error message.

## Run tests

```bash
# to run all tests
poetry run python -m pytest tests/ -v

# to run specific test examples
poetry run python -m unittest tests.test_dummy_adapter -v
poetry run python -m unittest tests.test_scheduler -v
```

## Dashboard

Two pages: **Runner** (upload YAML → queue an experiment) and **Results** (seed matrix + stability).

- Config to upload for dummy: `tests/dummy_linear.yaml`
- Remaining Azure / Slurm / ECR tests: [documentation/remaining-tests.md](documentation/remaining-tests.md)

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
