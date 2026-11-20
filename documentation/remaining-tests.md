# What remains to test (group checklist)

Branch: `fix/functional_slice`. Details: [option2-guide.md](./option2-guide.md), [ailab-singularity.md](./ailab-singularity.md).

## Already done (laptop)

- [x] Azure Postgres connection (firewall IP + `.env`)
- [x] API create → lease → complete (Step 1 smoke)
- [x] Local agent + dummy (`--backend local`), stop at `max_seeds`
- [x] Dashboard Option 2 queue + Results (upload `tests/dummy_linear.yaml`)

## Still open

### 1. API reachable from the AI-Lab

The lab **cannot** use `http://127.0.0.1:8000` on your laptop.

- [ ] Deploy / expose the FastAPI app on Azure (or another HTTPS URL), **or**
- [ ] Use a tunnel only for demos (not for the team’s long-term setup)

Same `.env` DB vars and `SEEDGUARD_AGENT_TOKEN` on that host.

### 2. Step 4 — Slurm + `dummy.sif` on the lab

- [ ] Pull `fix/functional_slice` on the login node
- [ ] Confirm `dummy.sif` exists (see Singularity runbook)
- [ ] Create/queue a dummy experiment (dashboard or `POST /experiments`) against the **public** API
- [ ] Run:

```bash
python -m agent.option2_agent \
  --api https://<public-api> \
  --token "$SEEDGUARD_AGENT_TOKEN" \
  --backend slurm \
  --image dummy=$HOME/dummy.sif \
  --workdir $HOME/sg-runs \
  --project-dir $HOME/SeedGuard \
  --adapters dummy \
  --once
```

- [ ] Confirm experiment `completed`, jobs in DB, Slurm logs OK  
  (also exercises heartbeat, `scancel`/cancel, and job-name resume if you interrupt)

### 3. Step 5 — ECR

- [ ] Rebuild `ecr.sif` with SeedGuard runner deps
- [ ] Apply Patch 7 (rank dump) on the lab ECR tree
- [ ] Smoke YAML with `max_train_steps: 20`
- [ ] Agent with `--adapters ecr --image ecr=$HOME/ecr.sif`

## Config file for the dashboard

Upload **`tests/dummy_linear.yaml`** for dummy runs. Other adapters need their own YAML and a matching agent `--adapters` / `--image` map.
