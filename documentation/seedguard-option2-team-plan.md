# SeedGuard — Option 2 Team Plan

**Status:** Design agreed · execution not started on `main`  
**Date:** 2026-11-17  
**How to use this file:** Sections 1–6 = shared understanding. **Section 7 = the build order** (follow that). Section 8 = parked work.

---

## 1. Decision (locked)

| Choice | Meaning |
|--------|---------|
| **Option 2** | Azure hosts the API + DB. A long-running **agent on the cluster login node** leases **whole experiments**, runs the **stopping loop**, and submits Slurm jobs. |
| **Mode A** | Each train seed = one Slurm job. Inside the container: `python -m runner.run` → `load_adapter` → train + evaluate + JSON. The adapter does **not** call `sbatch`. |

**Why:** The Azure API cannot reach university GPU nodes. The cluster *can* call Azure outbound. The agent **pulls** work; nothing connects inward. Slurm only launches a **command**, so the runner must be a CLI (`python -m runner.run`), not an in-process call from Azure.

**Coworker note (“backend can’t access nodes”):** That is about the **web API**, and it is expected. Confirm instead: login→Azure HTTPS, shared filesystem with nodes, and that a long-running agent is allowed on the login node.

---

## 2. Target architecture

```mermaid
flowchart LR
  Dash[Dashboard] -->|HTTPS| API[API + DB on Azure]
  Agent[Agent on login node] -->|lease / results HTTPS| API
  Agent -->|sbatch / sacct| Slurm
  Slurm --> Node[GPU node]
  Node --> Runner["singularity → python -m runner.run"]
  Runner --> Adapter[dummy / ecr / …]
```

| Component | Runs where | Owns | Must not |
|-----------|------------|------|----------|
| Dashboard | Laptop / Azure | Upload YAML, show matrix | Training logic |
| API + DB | Azure | Experiments, leases, results | Call `sbatch` or nodes |
| Agent | Login node | Stopping loop, Slurm submit/poll | Import adapters / score dumps |
| Runner | GPU node (container) | One seed: train → eval → JSON | Talk to the API |
| Adapter | Inside runner | Model-specific train/eval | Know Slurm or Azure |

**New model family** = new `.sif` + adapter + manifest. **Agent code stays the same.**

---

## 3. Three channels (do not mix)

| # | Channel | Who → whom | What |
|---|---------|------------|------|
| 1 | **HTTPS** | Agent → API | Lease, heartbeat, post results/decisions, complete (Bearer token) |
| 2 | **Slurm CLI** | Agent → Slurm | `sbatch` / `sacct` / `scancel` — never from Azure |
| 3 | **Shared FS** | Agent ↔ Runner | Agent writes `spec.yaml`; runner writes `seedN.json` |

```bash
# What each GPU job runs (Mode A)
singularity exec --nv <adapter.sif> \
  python -m runner.run runs/<exp>/spec.yaml \
    --train-seed N --out runs/<exp>/seedN.json
```

---

## 4. Mode B (branches today) vs Mode A (target)

| | Current branches (Mode B / hybrid) | Target (Mode A + Option 2) |
|--|-----------------------------------|----------------------------|
| Who knows Slurm | Adapter and/or API | Agent / SlurmBackend only |
| Train + eval | Often two jobs + dump upload | One job per train seed |
| Scoring | Often on API side | Inside runner / adapter |
| Stopping | Not wired on cluster path | Agent loop after each batch |
| Agent | Seed-job transport or ECR-specific | Lease **experiment** + run scheduler |

Do **not** merge `Backend_refactoring` as the final design: useful ideas (thin transport, lease stubs), wrong shape for Option 2 (API-side scoring, no adaptive stopping).

---

## 5. Stopping

### Across seeds (Case 1) — build this

Lives in the **agent’s** `run_experiment` loop. Prefer a pure function:

```text
decide(spec, stopping_rule, finished_results)
  → { action: "run" | "stop", seeds: [...], info: {...} }
```

| What | Where |
|------|--------|
| Rule (metric, min/max, batch, threshold) | YAML `stopping:` (add to `Spec`) |
| Cost facts (GPU, mem, time) | Manifest |
| Image paths, max parallel jobs | Agent local config |

**Before trusting today’s rule:** count only `status == "completed"`; prefer `min_seeds ≥ 3`; move config into YAML; wire into the agent loop (cluster path must not reject adaptive).

### Inside one training (`on_epoch`) — park for ECR

A callback cannot cross into the container. ECR does not call `on_epoch` today. Skip for now.

### Option 3 (later)

API could own `decide()` and lease seed-jobs. More DB work. Pure `decide()` makes that move cheap later — **do not build Option 3 now.**

---

## 6. API contract (needed by step 2)

### Dashboard

| Endpoint | Role |
|----------|------|
| `GET /adapters`, `GET /adapters/{name}` | Exists |
| `POST /specs/validate` | Exists |
| `POST /experiments` | **New:** spec + stopping → validate via **manifest** → `queued` → **202** `{experiment_id}` |
| `GET /experiments`, `GET /experiments/{id}` | Status, decisions, stability |
| `GET /experiments/{id}/jobs` | Seed matrix |
| `POST /experiments/{id}/cancel` | Cancel flag for agent heartbeat |

### Agent (`Authorization: Bearer <token>`)

| Endpoint | Role |
|----------|------|
| `POST /agent/experiments/lease` | Whole experiment + spec + stopping + resources, or **204** |
| `POST /agent/experiments/{id}/heartbeat` | Refresh lease; may return cancel |
| `POST /agent/experiments/{id}/jobs` | Runner JSON per seed (idempotent by attempt) |
| `POST /agent/experiments/{id}/decisions` | Stopping decision after each batch |
| `POST /agent/experiments/{id}/complete` | Final status + reason |

**Lease sketch:**

```json
// agent → API
{ "agent_id": "ailab-login-1", "adapters": ["dummy", "ecr"] }

// API → agent
{
  "experiment_id": "exp_7f3a",
  "lease_expires_at": "...",
  "code_commit": "a1b2c3d",
  "spec": { "adapter": "ecr", "seeds": { "train": [1,2,3,4,5], "infer": [0], "split": 0 }, "...": "..." },
  "stopping": { "metric": "recall@10", "min_seeds": 3, "max_seeds": 5, "batch_size": 3, "stability_threshold": 0.05 },
  "resources": { "gpus": 1, "mem": "48G", "time": "08:00:00" }
}
```

Image map stays on the agent: `--image dummy=/path/dummy.sif` (not in the API).

**Lifecycle:** `queued` → lease → `running` → `completed` | `failed` | `cancelled`; lease expiry without heartbeat → back to `queued`.

Reuse/extend `scripts/build.sql` and `fix/functional_slice` DB work; add experiments, decisions, and lease fields as needed.

---

## 7. Suggested order — each step proves one thing

Follow this sequence. Do not skip ahead to ECR.

```mermaid
flowchart TD
  S0[0. Five cluster checks] --> S1[1. SQL + API + curl with fake token]
  S1 --> S2[2. decide.py + unit tests]
  S2 --> S3[3. dummy.sif + hand-run runner on a node]
  S3 --> S4[4. Agent + dummy experiment E2E]
  S4 --> S5[5. ecr.sif + Patch 7 + tiny ECR smoke]
```

> **How it works (module map, API flow, local/lab smoke):** see
> [option2-guide.md](./option2-guide.md).

### Step 0 — Run the five cluster checks

**Proves:** Option 2 is possible on this cluster at all.

Suggested checks (login node):

1. Outbound HTTPS to the Azure API (e.g. `curl` `/docs` → 200)  
2. `sbatch` + `sacct` returns a real state after the job finishes  
3. Shared filesystem: write a file on login, `srun cat` it on a node  
4. Singularity starts on a GPU node (`srun … singularity exec … python --version`)  
5. Admins allow a long-running process on the login node (tmux / nohup / systemd user)

**If 1 or 5 fails:** Option 2 is blocked — fall back to Option 1 (dashboard + API + scheduler all on the login node).  
**If 2–4 fail:** fix cluster assumptions before writing agent code.

---

### Step 1 — Apply the SQL, deploy the API, test with `curl` + fake agent token

**Proves:** Control plane works with **no Slurm and no GPU**.

- Apply/extend DB schema (`scripts/build.sql` + experiment/lease/decision tables)  
- Deploy API (Azure or local) with a long random agent token in env  
- With `curl`: create an experiment → lease it → post a fake result → complete  
- Confirm lease expiry / 204 when queue empty / auth rejection without token  

**Also land here (small, needed for later steps):** async `POST /experiments` (202), validate via `load_manifest` (not heavy `load_adapter`).

---

### Step 2 — Add `decide.py` plus unit tests

**Proves:** Stopping logic is correct in isolation.

- Pure `decide(spec, stopping_rule, finished_results)` (wrap/replace today’s `next_batch` + `should_stop_sampling`)  
- Count only **completed** seeds toward min/max  
- Unit tests only — no cluster, no API  
- Optional: add `stopping:` to YAML / `Spec` so the rule is part of the hashed config  

---

### Step 3 — Build `dummy.sif`, run the runner by hand on a node

**Proves:** Mode A works (runner + adapter inside singularity on a real node).

Prerequisites in the repo:

- Restore/add CLI: `python -m runner.run <spec> --train-seed N --out <path>`  
- Image contains what the runner imports (compatible Python, pydantic, pyyaml, …)

```bash
srun singularity exec <dummy.sif> \
  python -m runner.run tests/dummy_linear.yaml \
  --train-seed 1 --out ~/out/seed1.json
# Expect: seed1.json with "status": "completed"
```

If this fails, the failure names the missing piece (Python version, package, bind path) — cheaper on dummy than on ECR.

---

### Step 4 — Start the agent with only `--image dummy=…` and create a dummy experiment from the API

**Proves:** Full Option 2 path end-to-end **without ECR**.

- Agent leases an **experiment** (not a raw ECR script job)  
- Runs `run_experiment` + `SlurmBackend` (stopping via `decide`)  
- Submits one job per seed → reads `seedN.json` → posts results/decisions → complete  
- Watch: lease → submit → post → stop on the rule  

Also needed for this step: `SlurmBackend` (freeze spec, `sbatch` the runner command, poll `sacct`, retry once with `--exclude` if JSON missing), heartbeat/cancel, job names like `sg-<exp>-seedN` for resume.

---

### Step 5 — Only then: rebuild `ecr.sif`, apply Patch 7, tiny ECR smoke

**Proves:** Real model works through the **same** pipeline.

- Rebuild image (Python new enough for SeedGuard deps + ECR’s torch stack; include pydantic/pyyaml)  
- Mode A adapter: plain subprocess inside the container (`ECR_LAUNCHER=local`), private workdir (port of `ecr_seed.sh`)  
- Apply **Patch 7** (rank dump / metric source) so `_evaluate` has a real file to read  
- Smoke with `max_train_steps: 20` so a seed takes **minutes**, not ~3h45  

Do **not** start here. Everything above must already work with dummy.

---

## 8. Repo snapshot (context for the team)

| Area | On `main` | Useful elsewhere | Needed |
|------|-----------|------------------|--------|
| Dummy + metrics + local stopping | Yes | — | Keep; extract Backend interface |
| Runner CLI | No | — | Step 3 |
| ECR adapter | No | `feature/ECR_adapter`, `Backend_refactoring` (Mode B) | Step 5 Mode A rewrite |
| Agent | No | Transport stubs / old ECR agent on branches | Step 4 Option 2 agent |
| DB | No | `fix/functional_slice` | Step 1 |
| Dashboard YAML upload | Sync `/experiment/run` | Results-via-API started | After step 4: async + poll |

---

## 9. Parked (after the pipeline works)

- Concurrent dump races (private workdir should fix)  
- AUC definition vs paper / ECR batch-averaged AUC  
- Provenance: split hash, `.sif` digest, stage-1 checkpoint hash  
- `on_epoch` early stop  
- Option 3 (scheduler inside API)  

---

## 10. One-sentence summary

**Cloud holds experiments and results; a login-node agent pulls work, decides how many seeds to run, and launches one containerized SeedGuard runner job per seed — adapters never talk to Slurm or Azure.**

---

*Combine of: group “prove one thing” execution order + architecture / contract / gap briefing. Diagrams render on GitHub and other Mermaid-capable Markdown viewers.*
