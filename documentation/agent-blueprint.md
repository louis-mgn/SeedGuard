# Spin up your own agent on the AI-Lab

One agent per person, on your own AAU account. The agent leases experiments from
the API over HTTPS, submits Slurm jobs, and posts results back. Everything it
runs comes from published artifacts, so there is no SeedGuard checkout, no image
to build, and nothing to compile.

Expect 20-30 minutes, most of it waiting on one 2.9 GB download. If you only
want the dummy adapter, more like 10.

## What you need first

- An AAU account with AI-Lab access, on the VPN.
- `ssh <you>@ailab-fe01.srv.aau.dk` works.
- A GitHub personal access token (classic) on **your own** account with only
  `read:packages` ticked. The packages belong to the SeedGuard repo; the token
  is yours.
- From whoever runs the control plane: the API URL, your agent token, and the
  agent id that token was issued for.

You do **not** need: a SeedGuard checkout, Singularity, a built `.sif`, the ECR
dataset (unless you intend to run ECR), or root.

## 1. Install ORAS

Images and the agent bundle are published as OCI artifacts. `oras` downloads
them as plain files, with no unpacking.

```bash
mkdir -p ~/bin
curl -fsSL https://github.com/oras-project/oras/releases/download/v1.2.0/oras_1.2.0_linux_amd64.tar.gz | tar -xz -C ~/bin oras
echo 'export PATH=$HOME/bin:$PATH' >> ~/.bashrc
export PATH=$HOME/bin:$PATH
```

```bash
oras login ghcr.io -u <your-github-username>
```

Paste the PAT when it asks for a password.

## 2. Install the agent's Python dependencies

The login node has Python 3.10 and the agent needs two packages. If `pip` is
missing, bootstrap it first (`ensurepip` is disabled here and you have no root):

```bash
python3 -m pip --version || { curl -sSO https://bootstrap.pypa.io/get-pip.py && python3 get-pip.py --user; }
```

```bash
python3 -m pip install --user pydantic pyyaml
```

## 3. Pull the bundle, then let it pull the rest

The bundle is small and carries the update script, so fetch it by hand once:

```bash
mkdir -p ~/agent-bundle
oras pull ghcr.io/louis-mgn/seedguard/agent:latest -o ~/agent-bundle
tar -xzf ~/agent-bundle/agent.tar.gz -C ~/agent-bundle
```

Everything after that is one command. It fetches the adapter images and the ECR
source, comparing registry digests first so it only downloads what changed:

```bash
bash ~/agent-bundle/scripts/cluster-update.sh
```

The ECR image is 2.9 GB and takes a few minutes on a good link. The dummy image
is ~300 MB. If a pull fails, nothing is replaced — the script stages each
download and only swaps it in once complete, so a broken transfer leaves your
working copy alone. Just run it again.

## 4. Write your launcher

```bash
nano ~/run_agent.sh
```

```bash
#!/bin/bash
umask 077

export API="https://<the-api-url>"
export SEEDGUARD_AGENT_TOKEN="<the agent token>"
export ECR_SRC="$HOME/ecr/src_emo"
export ECR_RUNS="$HOME/ecr/runs"

cd "$HOME/agent-bundle"

exec python3 -m agent.slurm_agent \
  --api "$API" \
  --backend slurm \
  --adapters ecr,dummy \
  --image "ecr=$HOME/images/ecr.sif" \
  --image "dummy=$HOME/images/dummy.sif" \
  --checkpoints "ecr=$HOME/ecr/runs/*/save" \
  --checkpoints "dummy=$HOME/artifacts/dummy/*.npy" \
  --workdir "$HOME/sg-runs"
```

`--workdir` must be absolute. Drop the `ecr` lines if you are not running ECR.

Your agent appears in the dashboard under an id that defaults to
`<user>@<hostname>`, e.g. `ab12cd@ailab-fe01`. It is what your teammates pick
from the Agent dropdown.

**Your token is bound to one agent id.** If the id you run under does not match
the one your token was issued for, every call is refused with `403`. So either
leave the default and tell whoever issued the token what it is, or set
`--agent-id` to exactly the id you were given. Do not copy a teammate's
`run_agent.sh` without changing both.

## 5. First run

```bash
setsid nohup bash ~/run_agent.sh >> ~/agent.log 2>&1 &
```

```bash
sleep 20; pgrep -fa slurm_agent | head -1
```

A PID and an empty log is correct: an idle agent polls every 15 seconds and logs
nothing. Within a few seconds you should also appear in the dashboard's Agent
dropdown. Queue an experiment there — dummy is the quickest first proof — and
watch:

```bash
tail -f ~/agent.log
```

You want `running experiment <id> adapter=dummy`, then one line per job.

## 6. Make it unattended

```bash
cp ~/agent-bundle/scripts/cluster-watch.sh ~/watch.sh
```

```bash
setsid nohup bash ~/watch.sh >> ~/agent-watch.log 2>&1 &
```

Every 10 minutes this runs the update, restarts the agent when a new bundle
lands and no jobs are in flight, and restarts it if it died. Copy it out of the
bundle as shown, so an update cannot rewrite the script while it is running.

Stopping everything:

```bash
pkill -f cluster-watch; pkill -f slurm_agent
```

## How work reaches you

Experiments can be pinned to one agent. In the dashboard:

- **train** runs may target `Any available`, in which case whichever agent polls
  first takes the job. The checkpoint it produces lands on *that* machine.
- **evaluate** runs must name an agent, and the checkpoint list then shows only
  that agent's checkpoints. Checkpoints are machine-local, so an evaluation
  cannot span two people's accounts.

An experiment pinned to you is offered to nobody else. One pinned to an agent
that is switched off waits in the queue until it comes back — it does not fail
and it does not go to someone else.

## Running ECR specifically

The image carries the code and the ML stack, not the data. `cluster-update.sh`
puts the ECR source at `$ECR_SRC` for you. You still need, on your account:

- its dataset and frozen backbones under `src_emo/data` and `src_emo/save`
  (`~/ecr/ailab_ecr/ecr_fetch.sh`, then `~/ecr/ailab_ecr/ecr_prepare.sh`),
- for `evaluate` runs, trained checkpoints under `$ECR_RUNS/<name>/save`.

That last point is the catch: a fresh agent has no ECR checkpoints, so it can
only run `train` (hours) until it has produced some. Dummy works immediately.

## Known walls on this cluster

| Symptom | Cause |
|---|---|
| `singularity: command not found` | It exists only on compute nodes. Use `sbatch`, never the login node. |
| `python: command not found` | The login node has `python3` only; `python` exists inside containers. |
| `ensurepip is disabled` | Debian-patched Python, no root. Use `get-pip.py --user`. |
| Jobs sit in `PD (BeginTime)` ~2 min | Normal here. Not a failure. |
| Name resolution fails inside a job | Compute nodes appear to have no working DNS. Pull on the login node. |
| `bad superblock for squashfs` | The `.sif` download was truncated. Re-run the update script. |
| A pasted command fails mid-token | Long lines wrap on paste. Use short lines or a script file. |
| Agent exits the moment you run it | Unknown flag for the installed bundle, or an empty token. |
| `403 Token belongs to ...` | Your `--agent-id` is not the id your token was issued for. |
| `FileNotFoundError` on `spec.yaml` | `--workdir` was relative. It must be absolute. |
| Closing SSH kills the agent | Launch with `setsid nohup`, or use the watcher. |
| Your agent is missing from the dropdown | It has not polled for 90 seconds. Check it is alive and that the API is reachable. |

## What runs where

- **Login node**: the agent, `oras` pulls, the watcher. No GPU work.
- **Compute nodes**: one Slurm job per seed or checkpoint, running the runner
  inside the image. No network.
- **Azure**: API and Postgres. The lab is inbound-only over VPN, which is why
  the agent polls out rather than Azure pushing in.
