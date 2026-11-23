# Step 4 — Option 2 agent + dummy (no ECR)

**Proves:** lease experiment → `decide` → run seeds → post results → complete.

Old `agent/slurm_agent.py` is untouched. Use `agent/option2_agent.py`.

---

## Pieces added

| File | Role |
|------|------|
| `src/scheduler/backends/base.py` | Backend protocol |
| `src/scheduler/backends/process.py` | `LocalProcessBackend` — `python -m runner.run` per seed |
| `src/scheduler/backends/slurm.py` | `SlurmBackend` — sbatch + singularity |
| `src/scheduler/experiment.py` | Loop driven by `decide()` |
| `agent/option2_agent.py` | Lease / heartbeat / post / complete |

---

## Local proof (this Windows machine)

No Slurm / no DB required for the unit tests:

```bash
poetry run python -m pytest tests/test_option2_loop.py -v
```

Offline one-shot with a lease file (still needs a **running API** only if you post; the pytest uses a fake API).

With a real API + Step 1 schema applied:

```powershell
$env:SEEDGUARD_AGENT_TOKEN = "dev-agent-token-change-me"
# 1) create experiment (202)
# 2) run agent once with local backend:
poetry run python -m agent.option2_agent `
  --api http://127.0.0.1:8000 `
  --token $env:SEEDGUARD_AGENT_TOKEN `
  --backend local `
  --workdir artifacts/agent-runs `
  --adapters dummy `
  --once
```

---

## Cluster proof (after Step 3 sif exists)

```bash
export SEEDGUARD_AGENT_TOKEN=...
python -m agent.option2_agent \
  --api https://<azure-app> \
  --token "$SEEDGUARD_AGENT_TOKEN" \
  --backend slurm \
  --image dummy=$HOME/dummy.sif \
  --project-dir $HOME/SeedGuard \
  --workdir $HOME/sg-runs \
  --adapters dummy \
  --once
```

**Pass:** API shows experiment `completed`, seed JSON posted, stopping decision stored.

---

## Next

Step 5 = ECR image + Mode A adapter + Patch 7. Do not start until dummy agent path works.
