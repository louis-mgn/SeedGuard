# Design documentation 

## Database schema 
### Description 
![db_schema](/documentation/DB_schema_SEEDGUARD.png)
Description of each table (what is stored, for what purpose...)

*specs*:    
- spec_id (uuid): unique identifier generated
- created_at (timestamptz): Timestamp of when the spec was registered in the database
- adapter_name (text): Name of the adapter being used (e.g. dummy or ecr)
- backbone_name (text): name of the specific model backbone used in the adpter (e.g. "linear" in dummy)  
- raw_config (jsonb): the full raw specification stored as a JSON blob   
- config_hash (text): a cryptographic hash of the configuration to uniquely identify and track this exact setup (computed from the raw file)  

This table stores the high-level experiment configuration provided by the user via the YAML file/dashboard's form. The `adapter_name` and `backbone_name` are duplicated out of the JSON only so you can filter without parsing it. A spec is immutable and never updated, and it's a separate table because one spec can be run many times. A same config would create the same hash, so submitting the same config twice reuses one row. 

*experiments*:
- experiment_id (uuid): unique identifier generated
- spec_id (uuid): FK, links an experiment to its specs
- status (text): the same values as for the job. Can take the following values : "completed", "failed", "queued", "cancelled" and "running"
- stopping (jsonb): the parameters for the scheduler (to decide when to stop the training), comes from the adapter 
- resources (jsonb): the parameters of the cluster nodes, also comes from the adpter. Used by the backend/runner to maximize the resources usage 
- cancel_requested (boolean): allow to differentiate between cancelled experiments initiated by the user or by an error of the system 
- lease_holder (text): agent id that is running the experiment "right now", set by the lease query. For instance, if agent A crashes, its leases expires (after heartbeat fails), agent B picks the experiment up. The real holder is B even though `target_agent` might have been A or NULL. This value stays when the experiment's status becomes "completed".
- lease_expires_at (timestamptz): give the time until when the lease is valid, function heartbeat extends this period
- stop_info (jsonb): never None, if there is no stopping activated then it will finish when all seeds are trained/evaluated and the reason will be `ran_all_listed_seeds`. 
- target_agent(text): FK, links an experiment to the agent that runned its jobs, IMPORTANT NUANCE: is where the user wants the experiment to run, it doesn't change. That's the difference if the `lease_holder`. For instance, target_agent is NULL for "run anywhere".
- created_at (timestamptz): Timestamp of when the experiment was registered in the database
- updated_at (timestamptz): Timestamp of when the experiment has a change of status, is the time of completion when the status of the experiment become "completed"

This table represent an experiment, that is to say a run of a spec. It carries 3 kind of data: 
- **Lifecycle**: status, created_at, updated_at.
- **Work-queue state**: lease_holder, lease_expires_at and cancel_requested. The lease is the crash-safety mechanism. If the agent dies, the lease expires and another lease call re-queues the experiment.
- **A snapshot of the rules**: stopping and resources, copied from the manifest at creation. This is what makes the rule effectively pre-registered: editing a manifest later can't change a running or past experiment, and you can always say which rule produced a result. That's why these data are not stored in the *specs* table or a potential *adapters* table

*experiment_jobs*:
- id (uuid): unique identifier generated for this specific execution 
- experiment_id (uuid): links this result back to its parent experiment in the *experiments* table. Reminder: inside 1 experiment, there may be several jobs (=training seeds). One job creates one checkpoint.
- train_seed (int): the specific training seed used for this run 
- attempt (int): part of the primary key so that if a job ended without a result file and the agent resubmitted it (with --exclude), a retried seed shows two entries (one failed, one succeeded).
- status (text): execution status of the job, is basically an enum that has not been enforced. Can take the following values : "running", "completed", "failed", "queued", "cancelled"
- result_blob (jsonb): flexible storage for evaluation metrics and results (the metrics chosen can vary)
- created_at (timestamptz): timestamp of when the job result was recorded

This table stores the output of individual training runs for specific training seeds. Inside `result_blob`, it also stores the evaluation of each infer seed for each training seed(=checkpoint). So, one row per finished training seed attempt. `result_blob` holds the runner's JSON unchanged, so the database never needs to know the adapter's metric names. That is what keeps it model-agnostic. Rows are append-only. 

*agents*:
- agent_id (text): unique identifier for the agent that defaults to  user@hostname
- adapters (jsonb): a list of adapters supported by this agent (got directly from cluster)
- checkpoints (jsonb): list of the checkpoints stored on this cluster (cluster equivalent to agent, because one agent lives on one cluster)
- last_seen_at (timestamptz): last time called 
- created_at (timestamptz): first time it's used (log purpose)

This table helps implement the multi-agent routing system, allowing our system to be more scalable: multiple trainings and/or evaluation can be runned at the same time. It is a registry of connected agents. 

*ledger_entries*:
- sequence_id (bigserial): strictly sequential (and auto-incremental), allows to know that for instance entry #5 must point to entry #4 via prev_hash. Exists for database performance, concurrency and canonical ordering purposes. For instance, concurrency wise, this database sequence acts as atomic gatekeeper, if two jobs or actions are run simultaneously.  
- entry_id (uuid): unique identifier for the ledger entry, useful for external API references if needed
- timestamp (timestamptz): the exact time the ledger entry was appended
- event_type (text): should behave as an enum, categorizes what happened, e.g "REGISTER_SPEC"... **TBD**
- payload (jsonb): data snapshot being recorded, can be a copy of the spec ID, resukt status, etc 
- prev_hash (text): cryptographic hash of the preceding row in the ledger (sequence_id - 1), makes the blockchain 
- current_has (text): The cryptographic hash calculated from combining prev_hash + payload + timestamp. If anyone alters a past row in the database, this hash won't match anymore, instantly exposing the tampering

This table is a ledger (= a digital record of all logs, each new row is linked to the previous one using cryptography, making past entries nearly impossible to change). Part of the security aspect of the project. 
It's not directly linked to the rest of the schema for several reasons : 
- immutability: entries are append-only, a foreign key constraint with cascade options could delete an entry and break the historical trail. 
- ledger tracks all kind of events, some of them might not map to a row in an another table like `specs`   
However, it is still tied to the database via its payload (that should include the spec_id or config_hash)


### Remarks 

Several normalization issues can be noticed :
- 1NF (first normal form) requires that every column holds atomic (indivisible) values and that there are no repeating groups or arrays. Would have been fine if we treated the JSON documents as an opque immutable blob like for the `payload` in the *ledger_entries* table. However, we do need to parse and/or update partially the other ones. We justify that 
- No 2NF violation, since all of our tables use single-column primary keys (*experiment_jobs* has a composite unique constraint but only one actual primary key that is the surrogate key `id`)
- Concerning 3NF (2NF + no transitive dependencies, non-key columns should not depend on other non-key columns):
    - in *specs*, `adapter_name` and `backbone_name` depend on `raw_config` since they are extracted, duplicated from it for easier indexing, that's **denormalization** which would be acceptable in that case since rows from *specs* are append-only.
    - in *experiments*, some attributes only apply when `status='running'` or `'completed'`. In pure 3NF designs, state-dependent attributes that are NULL for most of a row's lifecycle are often separated. However keeping them together here is standard practice for job queues. 
    - in *ledger_entries*, storing a computed hash, derived from other attributes (case of `current_hash`), is a a technical 3NF violation, but necessary for a hash-chained ledger


But we have to consider that the schema evolved several times and the current (and final) version is the result of a trade-off between a functional database and backend, and the time limitation that prevented us from doing huge refactoring. 
We could have implemented an adapter table, with an id, its name, its supported backbone models name, the stopping rule and resources but it would have meant that modifying the stopping and resources parameters at any point would break the historical continuity.    
We had an `experiment_decisions` table implemented but we chose to drop it in order to simplify a bit the system. Indeed we were already storing stop_info in `experiments` table, but it was not completely a duplication of data since we are now losing the logs of when there is no stopping (=the decision was to run).  
Finally, we chose to use the jsonb type since most of the stored data under this type has several formats possible. And yet, it's worth bearing in mind that we could have normalized `resources`, `stopping`, `stop_info` (inside *experiments*) and `adapters`, `checkpoints` (inside *agents*).

---
---
---
## Azure 

Azure is a cloud service. In our project, we use it to host the backend and the database. There is already a description of it in the report. 

## Key components 
### Agent 

**Beware** : this is not an AI agent, in our case it means : "autonomous background daemon that acts as a bridge between the SeedGuard web platform and the SLURM cluster".

A **daemon** is a background program that runs automatically without direct user control.

It lives on the login node of the AI-LAB cluster. Once started (also thanks to `watch.sh` running alongside it), it runs continuously in the background, periodically polling the SeedGuard API for queued jobs and automatically restarting itself if it crashes. The agent can only poll from the API, meaning that the backend on Azure can not push anything on the cluster. One agent leases whole experiments, runs the stopping loop, and submits Slurm jobs. Note that the agent does not train the model itself, it does not import adapters. 

      
![simplified_agent_interaction](./agent_simplified_sequence_uml.png)

We can recap how the agent communicates with the following table: 

| # | Channel | Who → whom | What |
|---|---------|------------|------|
| 1 | **HTTPS** | Agent → API | Lease, heartbeat, post results, complete (Bearer token) |
| 2 | **Slurm CLI** | Agent → Slurm | `sbatch` / `sacct` / `scancel` — never from Azure |
| 3 | **Shared FS** | Agent ↔ Runner | runner writes `seedN.json` |

We have several agents, one per group member's cluster. They all have the same functioning, it means that the system SeedGuard is able to run simultaneously several experiments. For the training mode, any available agent can be selected. However, for the evaluation mode the agent selection is filtered by the adapter. Indeed, some agent may have never trained a specific model, thus do not have checkpoints for this said model.   

**What the agent does, in order (functions with waterfall effect in `experiment.py`, `slurm.py`, `decide.py`)**
- Lease one queued experiment from the API (Bearer token). If none, sleep and retry.
- Freeze the spec to `runs/exp_id/spec.yaml`. The agent re-validates the spec itself and never trusts the API's payload.
- Builds a backend (local subprocess or Slurm + Singularity).
- Run the stopping loop (=calls ``run_experiment`` which loops ``decide()`` → ``backend.run_batch``). For each batch:
    - write one sbatch script per seed (job name `sg-<exp>-seed<N>`) and submit them all, which is what gives parallelism;
    - poll sacct, and as each seed finishes, read `seed<N>.json` and post it to the API;
    - when the whole batch is done, compute the stopping decision, and either launch the next batch or stop.
- Heartbeat from a timer inside the polling loop; a cancel answer triggers scancel on all of this experiment's jobs.
- Complete: post the final status and the reason of the stopping.

Callbacks, like `on_seed_done` so results reach the API as they arrive, not at the end, and resumability.

**Resumability** matters because the agent will restart sometimes. The rule is that the loop derives its state from stored results, never from memory. On (re)lease the agent asks the API for the seeds already finished. It then looks for in-flight Slurm jobs by their `sg-<exp>-seed<N>` name and adopts them, and only then continues. The job naming is what makes adoption possible.

**Remark**: in agent code, and in the backend files, there is the hypothetical necessary setup to run locally (on the computer), but it's unused. Everything, even the dummy adapter (=with linear regression as backbone model), is run on the cluster AI-LAb. Actually, there is even 2 local backends setup (`local.py` could be deleted) :

`local.py` is an older helper that runs a whole experiment inside the current Python process. `process.py` is the laptop stand-in for Slurm: it only runs the seeds it is given, each in its own process.

- `local.py` -> `run_local_experiment`. It receives an already loaded adapter and calls run_job directly, in the same process. It also owns the seed loop: with no stopping rule it runs every train seed; with a rule it batches seeds and calls should_stop_sampling itself. Tests such as test_scheduler.py still use it. The agent never imports it.

- `process.py` -> `LocalProcessBackend`. It implements the same `run_batch(spec, seeds)` contract as `SlurmBackend`. `run_experiment` has already chosen the seeds. This class freezes `spec.yaml`, then for each seed starts: `python -m runner.run spec.yaml --train-seed N --out seedN.json`
It waits for that process and reads the JSON. A cancel check can raise `ExperimentCancelled` before the next seed. The agent uses this when you pass `--backend local`.

**Cancel and heartbeat mechanisms**
- Cancel a queued experiment: the API sets cancelled immediately.
- Cancel a running one: the API sets cancel_requested. The next heartbeat sets a flag. The Slurm backend scancels the jobs it still has pending and the agent completes the experiment as cancelled.
- Claiming initial lease: The lease query sets `lease_holder = 'ailab-login-1'` and `lease_expires_at = now() + 5 minutes`, and flips status to running.
- Heartbeat: Every ~60s the agent calls heartbeat, which pushes `lease_expires_at` forward (+ 15 min). The `WHERE lease_holder = <me>` condition means only the owner can renew.
- Agent dies, heartbeats stop, but the lease is still valid: those Slurm jobs keep running. On restart, fixed paths (jobs/seedN.json, job name sg-<exp>-seedN) let the same agent adopt them and resume. 
- If the lease expires (`lease_expires_at` passes, so after 15min): the next lease call (sees `status = 'running' AND lease_expires_at < now()`) requeues the experiment. A heartbeat that gets 409 makes this agent stop without completing and without cancelling Slurm, so the next holder can adopt the jobs. Already-posted results come back inside the lease and count toward decide().

This create what we can call a **protection against a zombie agent**: suppose agent A stalls (network cut), its lease expires, and agent B takes over. When A wakes up and tries to post a result or heartbeat, the API checks lease_holder = 'A', finds it is now B, and answers 409 "lease lost". A then drops the experiment instead of two agents corrupting the same run. That check is the `_owns` function and the `WHERE lease_holder = ...` clauses in the code.

File-wise, we have: 

| File | Role |
|------|------|
| `src/scheduler/backends/base.py` | Backend protocol |
| `src/scheduler/backends/process.py` | `LocalProcessBackend` — `python -m runner.run` per seed |
| `src/scheduler/backends/slurm.py` | `SlurmBackend` — sbatch + singularity |
| `src/scheduler/experiment.py` | Loop driven by `decide()` |
| `agent/slurm_agent.py` | Lease / heartbeat / post / complete |

**RECAP: the agent leases whole experiments, runs decide() + a backend, posts results.**

### Adapters

The precise description of the backbone models used is in the report. Here is only the overview of how this entity works. 

Each job is a container with a fixed entrypoint, run by the job runner. SeedGuard only talks to the model through a small **contract**:
- `train(config, train_seed, split_seed)` returns a checkpoint plus its learning-curve metrics.
- `evaluate(checkpoint, infer_seed)` returns a dictionary of metric values that can be used that the stats engine.

Each model family gets an adapter that implements this contract and declares which metrics make sense for it. Acts as a translator between SeedGuard and each model family. Each one implements the same two functions, train(...) and evaluate(...), and declares which metrics are valid for it. To support a new model, you write a new adapte

Has 4 jobs :
- Load a model and data using the user's config. It reads the hyperparameters (learning rate, embedding size, etc.) and the dataset.
- Control every random source from the seeds it receives.
- Compute the metrics that are valid for this model family
- Return a standard result

For each family, the adapter must say which sources of randomness exist and which seed controls each one. For instance,
- the training seed for weight initialization, data order/batching, training-time sampling
- the infer seed for evaluation sampling, generation

Each adpater has at least 2 mandatory files:
- `manifest.py`: pure Python with no heavy imports. It holds the supported backbones, allowed parameters, valid metrics, the stochastic sources, the resources and stopping data. Used to get information about an adapter.
- `executor.py`: 

To implement completely a new adapter, a `.def` file is also needed. The agents are then updated to support the new adapter.

### Scheduler

??? 

### Runner 
???


### API 

It is only one API that we refactored into 2 files: one dashboard-facing and the other agent-facing so that the codebase is easier to understand.

#### Dashboard

| Endpoint | Role |
|----------|------|
| `GET /adapters`, `GET /adapters/{name}` | Exists |
| `POST /specs/validate` | Exists |
| `POST /experiments` | **New:** spec + stopping → validate via **manifest** → `queued` → **202** `{experiment_id}` |
| `GET /experiments`, `GET /experiments/{id}` | Status, decisions, stability |
| `GET /experiments/{id}/jobs` | Seed matrix |
| `POST /experiments/{id}/cancel` | Cancel flag for agent heartbeat |

#### Agent (`Authorization: Bearer <token>`)

| Endpoint | Role |
|----------|------|
| `POST /agent/experiments/lease` | Whole experiment + spec + stopping + resources, or **204** |
| `POST /agent/experiments/{id}/heartbeat` | Refresh lease; may return cancel |
| `POST /agent/experiments/{id}/jobs` | Runner JSON per seed (idempotent by attempt) |
| `POST /agent/experiments/{id}/decisions` | Stopping decision after each batch |
| `POST /agent/experiments/{id}/complete` | Final status + reason |

### Dashboard 

Runner → Run experiment: POST /experiments. Keep slurm_agent running or the experiment stays queued.
Results: lists experiments and shows the seed matrix.

---
---
---
## Architecture Schema

Explain model-agnostic 

Place	Process	What it does
Azure (or any host the login node can reach)	FastAPI + Postgres	Queue, lease, heartbeat, store results. Does not train.
Login node	python -m agent.slurm_agent --backend slurm	Leases work, calls decide(), submits and watches Slurm jobs, posts JSON.
Compute node	sbatch → singularity exec → python -m runner.run	One train seed, all inference seeds, one seedN.json.


Streamlit (the dashboard). It runs wherever you start streamlit run: your laptop, or a small server. It contains no logic and no secrets that matter. It talks only to the API over HTTPS: upload YAML, list experiments, poll for status, draw charts from GET /experiments/{id} and /jobs. If the dashboard host is down, nothing else is affected.

API + Postgres (Azure). Stateless HTTP service plus the database. It validates specs (importing only manifests, never executors), stores everything, and holds the lease state. It never contacts the cluster. Its only knowledge of the cluster is what agents post.

Agent (cluster login node). The only component that straddles both worlds. It needs outbound HTTPS to Azure, and local access to Slurm and the shared filesystem. It runs the stopping loop (decide), writes the spec file, submits jobs, polls sacct, reads result files, and posts them. It holds almost no state; on restart it rebuilds from the API's finished list, files on disk and Slurm job names.

Slurm and GPU nodes. Slurm is the cluster's own scheduler; you don't run it. For each seed it starts singularity exec ... python -m runner.run. Inside the container: the runner loads the adapter named in the spec, which runs ECR as a subprocess, computes metrics and writes one JSON file. The node never contacts Azure or the agent.

Shared filesystem. The only channel between agent and node: spec.yaml in, seedN.json out, plus logs and checkpoints.

What lives where, by data type:

| Data	             | Where     |
| :----------------- | :-------- | 
|Specs, experiments, results, decisions, ledger |	Postgres on Azure |
|Spec file for a run, result JSON, logs |	Shared filesystem on the cluster |
|Checkpoints (large)	| Shared filesystem on the cluster, referenced by hash |
|Images (.sif) |	Shared filesystem on the cluster |
|Manifests (rules, resources) | In the code; copied into experiments at creation |
|Tokens	| Azure app settings and the agent's environment |


6. One flow, end to end
You upload a YAML in Streamlit. It parses it and calls POST /experiments.
The API validates (spec, then manifest), inserts the specs row (or reuses the hash) and an experiments row with the manifest's rule and resources, status queued.
The agent's next lease call (every ~30 s) claims it with a locking query and gets the spec, rule, resources and any finished seeds. Status becomes running.
The agent calls decide(), posts the decision, writes spec.yaml, submits one sbatch per seed and polls.
Each node runs the runner, which writes seedN.json and exits.
The agent reads each file as it appears and posts it. The API inserts an experiment_jobs row.
When the batch is finished the agent runs decide() again: another batch, or stop.
The agent posts complete, the API sets the final status, completed_at and stop_info.
Streamlit, polling GET /experiments/{id}, shows the seed matrix and stability, and you can read the decisions that explain why it stopped.

7. Things worth saying in your justification
Immutability and snapshots make results auditable: spec by hash, the rule at the time, every attempt.
The result blob keeps the system model-agnostic: a new adapter needs no schema change.
Leases make a dead agent recoverable without an operator.
Idempotent writes via the unique key make network retries safe.
Pull-based agent means the cluster stays closed to inbound traffic.


Cloud holds experiments and results; a login-node agent pulls work, decides how many seeds to run, and launches one containerized SeedGuard runner job per seed — adapters never talk to Slurm or Azure.


---
---
---
## Workflow 
### Life cycle of an experiment 

Lifecycle: queued → lease → running → completed | failed | cancelled; lease expiry without heartbeat → back to queued.

queued ──lease──► running ──complete──► completed | failed
   ▲                 │  └─cancel flag──► cancelled
   └─lease expires───┘   (no heartbeat)


## AI-Lab & Singularity 
### Singularity

Singularity is a container platform. We build containers using Singularity from definition file (`.def`), and then run them on AI-LAB, the university clusters.
AS already mentionned in the report, we use it so that it's scalable (software portable and reproducible). 

Since we use multiple agents, we need reproducible, verifiable and production-quality containers. That's why we are building SIF files (images) from Singularity definition files. 

Several entities are coded inside images: 
- the adapters (dummy, ecr...)

As described in the Security part, Singularity also contributes to make our system more secure.

### AI-Lab

AI-LAB is a high-performance computing platform designed specifically for students at Aalborg University. It provides access to (allegedly) powerful GPUs and computing resources for:
- Training machine learning models
- Running deep learning experiments
- Processing large datasets
- Conducting research simulations

There is a front-end (login) node (`ailab-fe01`). It is used to download files, edit scripts, and run lightweight background managers. There are also compute nodes (with GPU)(`ailab-l4-*`). **The agent is running continously on the login node**. It polls the SeedGuard backend for experiments, and whenever a training or evaluation job arrives, the agent automatically submits a SLURM job (sbatch) to run the heavy work on a compute node 

Slurm is a job scheduling system that:
- Manages resources: Allocates CPUs, GPUs, and memory to your jobs
- Queues jobs: Organizes jobs when resources are busy
- Ensures fairness: Prevents any single user from monopolizing resources

AI-LAB offers two methods for running jobs:
- srun - Interactive jobs for testing and debugging
- sbatch - Batch jobs for longer computations

---
So, the agent receives a training or evaluation job from SeedGuard API, it looks up the corresponding image path  (pulled beforehand). Then the agent generates and submits a SLURM batch Script to the compute queue. SLURM allocates a compte node with GPU, the job starts the container so the code runs inside container's environment while saving checkpoints back in a Ceph storage mounted on the cluster. 
---

Ceph is a free, open-source software-defined storage platform that combines object, block, and file storage into a single distributed cluster on standard hardware

#### A quick word about the setup (=what lives on the cluster)

We use GitHub Container Registry (ghcr.io), coupled with ORAS (OCI Registry As Storage) that treats GHCR like a general-purpose artifact server. It allows us to push and pull arbitrary files like `.sif` container files, `.tar.gz` archives... instead of standard Docker layers. 

This replaces the necessity to clone our repo on the cluster (that is not good practice). Instead, we package agent script, training source code, and pre-built container (`.sif` files) into versioned OCI artifacts on `ghcr.io`. Since the GHCR packages are private, `oras login` uses our GitHub Personal Access Token to authenticate and pull them directly onto the cluster. 

With this setup, we are able to pull in `$HOME/agent-bundle` all the files, scripts of the repo that the agent needs to call, without having to clone the repo on the cluster. 


---
---
---
## 3 main axes 

Recap the features implemented for each part of the project + various remarks (for instance what is lacking, ideas for potential further development)

### Scalability 

Ok guys, good news, we are completely done with infra work, just need someone to review and merge my PRs and do a migration for the agents table and then we can all use our own accounts to create experiments. I have created a document that can be used (once the PRs are merged and tested) and the good part about all of this is that it greatly improves all three aspects of our project. It makes it more scalable because we can use multiple agents at once, more secure thanks to the agent id and token pair identity check and more usable (especially if we consider this as an open source project where any user could login with PAT on their server and spin up their own agent). So good for both functionality and worth a report mention. Besides support for more models and datasets (aka more adapters) everything is in place for scalability, but if I miss something and it's not like that, let me know. Other than that still some work to do on security, databases, cleanup and the big scary one which is the report, so we need all hands on deck for this last 2 weeks (time to tryhard guys). The more detailed and polished document has been pushed on main (praise Claude), but the original which is my clumsy handwritten one I can put here, follow mine and if something doesn't work default to the one in the repo.

### Usability 

Reminder that our project is doing right now **Evaluation stability analysis**:

1 config + looking for **how much its reported metrics changes with the seed**. It is where the training x inference seed matrix (with variance decomposition and best-of-k inflation attack) can be directly applied.

The seed matrix refers to the following example :
    5 training seeds × 5 inference seeds = 5 trained models, 25 evaluations

**Worth bearing in mind : training seed produces a checkpoint and inference seed only affects what happens when you evaluate that checkpoint, so 5 checkpoints 5 times each in this example (training axis is where we save cost while inference axis is cheap and can be run in full)**


#### What is missing ? 

[17:10, 09/12/2026] Cosmin: Tbh now thinking about it, it would be better if we were to have a tab where we display each seed and what kind of config it was trained on and store each seed in the db
[17:10, 09/12/2026] Cosmin: We won't have time to do this probably
[17:10, 09/12/2026] Cosmin: But we can mention it
[17:10, 09/12/2026] Cosmin: Because right now when I look at a seed I don't know what adapter this used, what batch size it used, if it had masking enabled or not
[17:11, 09/12/2026] Cosmin: But again, this is advanced stuff and we can mention it in the report

### Security 

SIF supports security and integrity through the ability to cryptographically sign a container, creating a signature block within the SIF file which can guarantee immutability and provide accountability as to who signed it

prevent users from escalating privileges once they are inside of a container