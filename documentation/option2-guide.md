# SeedGuard Option 2 — How it works

This document explains the Option 2 architecture end to end: what each piece
does, how data flows, and how to run a smoke test. For the build order and
cluster checklist, see [seedguard-option2-team-plan.md](./seedguard-option2-team-plan.md).
For AI-Lab Singularity quirks, see [ailab-singularity.md](./ailab-singularity.md).
Group checklist of what is still untested on Azure/Slurm/ECR:
[remaining-tests.md](./remaining-tests.md).

---

## 1. What Option 2 is

**Control plane** (Azure): FastAPI + Postgres. Accepts experiment YAML, stores
queue/lease/results. Does **not** train models.

**Execution plane** (your laptop or AI-Lab login node): the Option 2 agent.
Leases experiments, decides which seeds to run, submits jobs, posts results.

**Mode A**: each train seed is `python -m runner.run` inside a Singularity image
on a compute node (or a local subprocess for smoke tests). Adapters do not call
`sbatch` themselves.

```
  Client / dashboard          Azure API + DB           Agent (login / laptop)
  --------------------        ----------------         ----------------------
  POST /experiments  ------>  queue row                |
                              status=queued            |
                                                       |  POST /agent/.../lease
                              status=running  <------- |
                                                       |  decide() → backend
                                                       |  POST .../jobs
                                                       |  POST .../decisions
                                                       |  POST .../complete
                              status=completed <------ |
```

The older sync route `POST /experiment/run` still exists and trains inline.
Option 2 does **not** replace it; it runs alongside (`src/api/main.py` mounts
both).

---

## 2. Pieces and their jobs

| Piece | Path | Job |
|-------|------|-----|
| Option 2 API | `src/api/option2.py` | Queue, lease, heartbeat, store jobs/decisions, complete/cancel |
| DB helpers | `src/db/experiments.py` | SQL against live Azure `experiments` / `experiment_jobs` / `experiment_decisions` |
| Agent | `agent/option2_agent.py` | HTTP client + lease loop; builds local or Slurm backend |
| Experiment loop | `src/scheduler/experiment.py` | `decide` → `backend.run_batch` until stop |
| Decide | `src/scheduler/decide.py` | Pure function: next seed batch or stop (no I/O) |
| Local backend | `src/scheduler/backends/process.py` | One `runner.run` subprocess per seed |
| Slurm backend | `src/scheduler/backends/slurm.py` | One `sbatch` + Singularity per seed; polls for `seedN.json` |
| Runner CLI | `runner/run.py` | One train seed + all infer seeds → JSON result |
| Dummy adapter | `src/adapters/dummy/` | Fast CPU stand-in for pipeline tests |
| ECR adapter (Mode A) | `src/adapters/ecr/executor.py` | In-container `train_rec.py` + Patch 7 rank dump scoring |

---

## 3. Lifecycle of one experiment

1. **Create** — Client sends YAML + optional `stopping` / `resources`.
   API validates via `Spec` + adapter `manifest` (not the heavy executor),
   inserts `specs` + `experiments` with `status=queued`. Returns `202` and
   `experiment_id`.

2. **Lease** — Agent calls `POST /agent/experiments/lease` with its
   `agent_id` and adapter list (`dummy`, `ecr`, …). Oldest matching queued
   row becomes `running`; lease expires after 15 minutes unless heartbeated.
   Empty queue → HTTP `204`.

3. **Decide** — `decide(spec, stopping, finished_jobs)` returns either
   `{action: "run", seeds: [...]}` or `{action: "stop", info: {...}}`.
   Only **completed** seeds count toward `min_seeds` / `max_seeds` / stability.
   Failed seeds do not fill the cap, and are not re-queued unless removed from
   `finished`.

4. **Run batch** — Backend runs those seeds and returns `{seed: job_dict}`.
   Same JSON shape whether local or Slurm.

5. **Report** — Agent POSTs each job result and each decision. A background
   heartbeat thread (every `--heartbeat-seconds`, default 60) keeps the
   15-minute lease alive during long Slurm batches and surfaces
   `cancel_requested`.

6. **Complete** — When decide says stop, agent POSTs
   `.../complete` with `completed` / `failed` / `cancelled` and `stop_info`.
   Lease fields are cleared.

**Cancel.** `POST /experiments/{id}/cancel` cancels a queued experiment at
once. For a running one it sets a flag; the agent sees it on the next
heartbeat, `scancel`s its pending Slurm jobs, and completes as `cancelled`.

**Resume.** The lease response includes the jobs already stored (latest
attempt per seed), so a re-leased experiment only runs the missing seeds.
Re-posted seeds use `attempt = stored + 1`. On Slurm, paths are fixed per
experiment (`<workdir>/<experiment_id>/jobs/seedN.*`): a restarted agent adopts
a still-queued `sg-<exp8>-seedN` job, or reads a finished `seedN.json` that was
never posted. If the agent loses its lease (heartbeat gets 409), it stops
without completing and leaves Slurm jobs running for the next holder.

---

## 4. Stopping rule shape

Either as a `stopping:` block in the YAML (part of the hashed spec) or as the
`stopping` field of `POST /experiments` (which overrides the YAML). Stored on
the experiment row. `metric` must be one of the spec's `metrics`, and
`max_seeds >= min_seeds`; otherwise create returns 422. The runner never sees
`stopping` (it is dropped from the frozen `spec.yaml`).

```json
{
  "metric": "mse",
  "min_seeds": 2,
  "max_seeds": 2,
  "batch_size": 2,
  "stability_threshold": 1.0
}
```

| Field | Meaning |
|-------|---------|
| `metric` | Which metric to average over infer seeds (default: first in spec) |
| `min_seeds` | Do not stop before this many **completed** seeds |
| `max_seeds` | Hard cap on completed seeds |
| `batch_size` | How many new seeds to launch per decide step |
| `stability_threshold` | Case-1 stability check (see `src/scheduler/stopping.py`) |

If `stopping` is omitted / empty, decide runs every listed train seed once.

---

## 5. Auth and environment

| Variable | Where | Purpose |
|----------|-------|---------|
| `SEEDGUARD_AGENT_TOKEN` | API `.env` + agent `--token` | Bearer shared secret for `/agent/*` |
| `DATABASE_URL` (or project DB vars) | API | Azure Postgres connection |
| `PYTHONPATH=.` | Agent / runner | Import `src` and `runner` |
| `ECR_SRC`, `ECR_RUNS`, `ECR_SIF`, `ECR_LAUNCHER` | ECR jobs | Mode A paths; keep `ECR_LAUNCHER=local` inside the container |

Public create/list/get/cancel routes do **not** require the agent token.
All `/agent/*` routes do.

---

## 6. Local dummy smoke (proven path)

Terminal A — API (from repo root, with `.env` loaded):

```powershell
$env:PYTHONPATH = "."
poetry run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal B — create experiment (plain YAML string, not a `Get-Content` object):

```powershell
$env:PYTHONPATH = "."
Get-Content .env | Where-Object { $_ -match '^SEEDGUARD_AGENT_TOKEN=' } | ForEach-Object {
  Set-Item Env:SEEDGUARD_AGENT_TOKEN ($_ -replace '^SEEDGUARD_AGENT_TOKEN=','')
}
$yaml = [System.IO.File]::ReadAllText("$PWD\tests\dummy_linear.yaml")
$payload = @{
  config = $yaml
  stopping = @{
    metric = "mse"
    min_seeds = 2
    max_seeds = 2
    batch_size = 2
    stability_threshold = 1.0
  }
} | ConvertTo-Json -Depth 6
$created = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/experiments `
  -ContentType "application/json; charset=utf-8" -Body $payload
$created
```

Terminal B — agent:

```powershell
poetry run python -m agent.option2_agent `
  --api http://127.0.0.1:8000 `
  --token $env:SEEDGUARD_AGENT_TOKEN `
  --backend local `
  --workdir artifacts/agent-runs `
  --adapters dummy `
  --once
```

Expect: lease → seeds 1–2 completed under `artifacts/agent-runs/<id>/` →
experiment status `completed` with stop at `max_seeds`.

---

## 7. AI-Lab path (next proof)

Same agent, Slurm backend, after `dummy.sif` exists on a shared path:

```bash
python -m agent.option2_agent \
  --api https://<azure-api> \
  --token "$SEEDGUARD_AGENT_TOKEN" \
  --backend slurm \
  --image dummy=$HOME/dummy.sif \
  --workdir $HOME/sg-runs \
  --project-dir $HOME/SeedGuard \
  --adapters dummy \
  --once
```

Notes:

- Slurm resources per seed come from the adapter manifest's `resources`
  (e.g. ECR: 1 GPU, 48G, 8h), overridden key by key by the experiment's
  `resources`. Add `--max-parallel N` to cap concurrent jobs per experiment.
- The lease includes the API's `code_commit`; the agent warns if its own
  checkout differs. Set `SEEDGUARD_CODE_COMMIT` on Azure if it has no `.git`.
- Run the agent on the **login node**; Singularity runs on **compute** nodes.
- Prefer `sbatch` (the Slurm backend already does). See ailab-singularity.md.
- Bind / `PYTHONPATH` must make the SeedGuard checkout visible inside the job.

---

## 8. Mode A vs Mode B (ECR)

| | Mode A (Option 2) | Mode B (legacy) |
|--|-------------------|-----------------|
| Who submits Slurm | Agent `SlurmBackend` | Adapter itself |
| Where adapter runs | Inside container on GPU node | Often on login node |
| `ECR_LAUNCHER` | `local` (default in Mode A code) | `slurm` |
| Code | `src/adapters/ecr/executor.py` | `executor_mode_b_legacy.py` |

Private workdirs (`src/adapters/ecr/workdir.py`) keep concurrent seeds from
racing on shared ECR `save/` trees. Metrics come from Patch 7 rank dumps
(`scoring.py` + `PATCHES.md`).

---

## 9. Key JSON contracts

**Lease response** (agent):

```json
{
  "experiment_id": "...",
  "lease_expires_at": "...",
  "spec": { "...": "full YAML object" },
  "stopping": { "metric": "mse", "min_seeds": 2, "max_seeds": 2 },
  "resources": { "gpus": 1, "mem": "4G", "time": "00:15:00" },
  "adapter": "dummy",
  "code_commit": "ca76a2f…",
  "jobs": [ { "train_seed": 1, "attempt": 1, "status": "completed", "result": { } } ]
}
```

**Job result** (from runner / posted by agent):

```json
{
  "train_seed": 1,
  "split_seed": 0,
  "status": "completed",
  "metrics": { "0": { "mse": 0.01 } },
  "fingerprint": { "...": "..." }
}
```

Failed jobs use `"status": "failed"` and an `"error"` traceback string; the
loop continues so decide can still stop on other completed seeds.

---

## 10. Dashboard (Streamlit)

```powershell
$env:PYTHONPATH = "."
# optional: $env:SEEDGUARD_API_URL = "http://127.0.0.1:8000"
poetry run streamlit run dashboard/app.py
```

- **Runner → Queue for agent (Option 2):** `POST /experiments`, then polls status.
  Keep `option2_agent` running or the experiment stays `queued`.
- **Runner → Run now (legacy sync):** still calls `POST /experiment/run`.
- **Results:** lists Option 2 experiments (and legacy sync ids), shows the seed matrix.

## 11. What is intentionally out of scope here

- Option 3 (decide living in the cloud and pushing only seed jobs)
- Full ECR production training until dummy Slurm E2E is green (Step 5 in the team plan)

---

## 12. File map (quick jump)

```
agent/option2_agent.py          # lease loop + API client
runner/run.py                   # one seed → JSON
src/api/option2.py              # FastAPI routes
src/db/experiments.py           # Postgres queue / lease / jobs
src/scheduler/decide.py         # pure stopping / next batch
src/scheduler/experiment.py     # decide + backend loop
src/scheduler/backends/base.py  # Backend protocol
src/scheduler/backends/process.py
src/scheduler/backends/slurm.py
src/adapters/dummy/             # smoke adapter
src/adapters/ecr/               # Mode A ECR + scoring + workdir
documentation/ailab-singularity.md
documentation/seedguard-option2-team-plan.md
```
