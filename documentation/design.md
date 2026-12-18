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
- checkpoints (jsonb): list of the checkpoints (identifiers) stored on this cluster (cluster equivalent to agent, because one agent lives on one cluster)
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
- 1NF (first normal form) requires that every column holds atomic (indivisible) values and that there are no repeating groups or arrays. Would have been fine if we treated the JSON documents as an opque immutable blob like for the `payload` in the *ledger_entries* table. However, we do need to parse and/or update partially the other ones. We consider that it is acceptable since JSON blob like `specs.raw_config` and `experiment_jobs.result_blob` represent structures that vary wildly across models and are stored/retrieved as whole documents.
- No 2NF violation, since all of our tables use single-column primary keys (*experiment_jobs* has a composite unique constraint but only one actual primary key that is the surrogate key `id`)
- Concerning 3NF (2NF + no transitive dependencies, non-key columns should not depend on other non-key columns):
    - in *specs*, `adapter_name` and `backbone_name` depend on `raw_config` since they are extracted, duplicated from it for easier indexing, that's **denormalization** which would be acceptable in that case since rows from *specs* are append-only.
    - in *experiments*, some attributes only apply when `status='running'` or `'completed'`. In pure 3NF designs, state-dependent attributes that are NULL for most of a row's lifecycle are often separated. However keeping them together here is standard practice for job queues.
    - in *ledger_entries*, storing a computed hash, derived from other attributes (case of `current_hash`), is a a technical 3NF violation, but necessary for a hash-chained ledger


But we have to consider that the schema evolved several times and the current (and final) version is the result of a trade-off between a functional database and backend, and the time limitation that prevented us from doing huge refactoring.
We could have implemented an adapter table, with an id, its name, its supported backbone models name, the stopping rule and resources but it would have meant that modifying the stopping and resources parameters at any point would break the historical continuity.
We had an `experiment_decisions` table implemented but we chose to drop it in order to simplify a bit the system. Indeed we were already storing stop_info in `experiments` table, but it was not completely a duplication of data since we are now losing the logs of when there is no stopping (=the decision was to run).\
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

*The following UML sequence diagram gives a simplified version of the workflow to report on the communicationn channels of the agent*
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
| `src/scheduler/experiment.py` | Loop driven by `decide()`, acts as the "brain" of the agent |
| `agent/slurm_agent.py` | Lease / heartbeat / post / complete |

**RECAP: the agent leases whole experiments, runs decide() + a backend, posts results.**

### Adapters

The precise description of the backbone models (linear regression in `/dummy`, ECR in `/ecr` and distliBERT inside `/distilbert`) used is in the report. Here is only the overview of how this entity works.

An adapter translates between SeedGuard and one model family. SeedGuard never calls a model directly: for each training seed, the agent generates a Slurm batch script and submits it. On the GPU node, that script **starts the adapter's container image** (singularity exec) and runs the same command for every adapter (model-agnostic property): `python -m runner.run <spec> --train-seed <N> --out <result.json>`. The runner loads the adapter named in the spec, calls train, evaluate and fingerprint, and writes the result file, which the agent reads back. Supporting a new model family therefore changes only the image and the adapter, not the agent, the API or the scheduler.

#### The contract

- `train(spec, train_seed, split_seed)` trains one model and returns a `TrainResult`
  (checkpoint path and hash, split hash, learning curve). The split seed is an unused input that stayed from the first iteration (out of scope of study).
- `evaluate(result, infer_seed, metrics)` evaluates that trained model with one
  inference seed and returns `{metric_name: value}`.
- `fingerprint()` returns what is needed to reproduce the run (library versions,
  code commit, dataset hash), for logging.

The runner calls these, adds checks (determinism, whether the inference seed has
any effect), and writes one standard JSON result per training seed.

#### What an adapter is responsible for

- Loading the model and data from the user's config (hyperparameters, dataset).
- Controlling every random source from the seeds it receives.
- Computing only the metrics that are valid for its family.
- Declaring its sources of randomness and which seed controls each one, for example:
  - train seed: weight initialization, data order, training-time sampling...
  - infer seed: evaluation sampling, generation...

#### Files

Every adapter has two mandatory files:

- `manifest.py`: plain declarations, with no heavy imports (never the model library).
  It lists the supported backbones and their allowed hyperparameters, the valid
  metrics, the stochastic sources, the resources a job needs (GPUs, memory, time
  limit) and the default seed-stopping rule. The API and dashboard import it to
  validate specs and to offer metrics; the values for resources and stopping are
  copied into each experiment when it is created.
- `executor.py`: implements `train`, `evaluate` and `fingerprint`. It may import
  the heavy libraries, and only runs inside the adapter's container.

To make an adapter runnable on the cluster you also need:

- a `.def` file building its container image (one image per adapter, so
  dependencies of different libraries cannot conflict). The image must include
  what the runner needs: SeedGuard's dependencies and a compatible Python;
- the image registered with the agent (`--image <adapter>=<path to .sif>`).
  No agent code changes.

### Scheduler

The scheduler decides how many training seeds an experiment needs and runs them.
Its goal is to stop as soon as the metrics are stable across seeds, rather than
always training every seed in the list (about 3 h 45 min per seed for ECR).

It is not a separate service. It runs inside the agent on the cluster, and is split in two so the logic can be tested without a cluster:

- **The decision** (`decide`) is a pure function (=the function return values are identical for identical arguments + no side effects). Its inputs are the experiment's seed pool, the results of the seeds already finished, the stopping rule and the metric. It reads and writes nothing, and returns either `run <seeds>` or `stop`, with the reason and the numbers behind it.
- **The execution** (the agent's loop, in `run_experimentin()`, `src/scheduler/experiment.py`) calls `decide`, submits the chosen seeds to Slurm, waits for them, posts each result to the API, and calls `decide` again.

#### The loop

1. Ask `decide` what to do, given the results so far (none at the start).
2. If `run`: submit one Slurm job per seed (= a batch !), all at once so they run in parallel, and wait until the whole batch is finished.
3. Post each seed's result as it arrives. Go back to step 1.
4. If `stop`: report the experiment as completed, with the stop reason.

#### Inputs

| Input | Source |
|---|---|
| Seed pool (`seeds.train`) | the user's specs |
| Metric to judge | the first metric of the spec, unless the rule names one |
| Stopping rule: `min_seeds`, `max_seeds`, `batch_size`, `stability_threshold` | the adapter's manifest, copied into the experiment when it is created |
| Resources per job (GPUs, memory, time) | the adapter's manifest, same copy |
| Maximum parallel jobs, images, paths | the agent's own configuration |

Stopping rule description:
| Field | Meaning |
|-------|---------|
| `metric` | Which metric to average over infer seeds (default: first in spec) |
| `min_seeds` | Do not stop before this many **completed** seeds |
| `max_seeds` | Hard cap on completed seeds |
| `batch_size` | How many new seeds to launch per decide step |
| `stability_threshold` | Case-1 stability check (see `src/scheduler/stopping.py`) |


Copying the rule into the experiment fixes it before any result exists, and later edits to a manifest do not change a running or past experiment.

#### The decision rule

Each finished seed gets one score: **the mean of the metric over its inference seeds**.
Only completed seeds count. A failed seed is recorded but does not count towards `min_seeds` or `max_seeds`, and is not picked again.
It calls functions from `src/scheduler/stopping.py` and `src/stats/stability.py`.

`decide` then applies, in this order:

1. **Stop, `reached_max_seeds`**: the number of completed seeds reached the cap (`max_seeds`, or the size of the seed pool).
2. **Stop, `seed_pool_exhausted`**: no unused seed is left.
3. **Run**: fewer than `min_seeds` completed seeds, so a stability test would not be meaningful yet. The batch is large enough to reach `min_seeds`.
4. **Stop, `scores_stable`**: with at least `min_seeds` scores, the relative standard deviation (std / |mean|) is at most `stability_threshold`.
5. **Run, `scores_unstable`**: otherwise launch another batch of `batch_size` seeds, never exceeding the cap.

Seeds are taken in the order of the user's list.

#### Failures and restarts

- A seed whose runner reports `failed` is a result, not a scheduling problem, and
  it is not retried.
- A seed with no result file (node fault, out of memory, time limit) is
  resubmitted once, excluding the node that failed. Each try is stored as an
  attempt.
- The loop keeps no state of its own. After an agent restart it rebuilds from the
  results stored in the API, the result files on disk, and the Slurm jobs found by
  name, then calls `decide` again.
- A cancel request, delivered with the heartbeat, cancels the experiment's Slurm
  jobs.

#### Limits

- Seeds of one batch run in parallel, up to the agent's maximum number of jobs.
- Only the across-seed question ("do we need another seed?") is handled. **Stopping a single training early is not implemented.**

The **early stopping** has not been implemented by lack of time (though the callback `on_epoch` in the adapters was for this purpose). We would have used a patience counter (= a number that tracks how many epochs in a row the model has failed to improve) based on whether a monitored metric (probably validation loss) improves.

On each epoch:
- track the best validation loss seen so far (best_val_loss).
- if the new validation loss is lower than best_val_loss (optionally by at least a small threshold called min_delta),
    - update best_val_loss, save the model weights, and reset the counter to 0.
    - if it doesn't improve, add 1 to the counter.

Once the counter hits the patience value (for example, 5 epochs in a row with no improvement), training stops and we restore the best saved weights.

### Runner

The runner (`runner/run.py`) executes **one job: one training seed and all of its inference seeds**. In the use case with AI-Lab, it runs in the container on the node, using code mounted from the shared filesystem. It is started by the Slurm script the agent generates.

The runner:

1. Reads and validates the spec, loads the adapter named in it, and checks the spec
   against the adapter's manifest.
2. Trains with the given seed, then evaluates the trained model with every
   inference seed in the spec.
3. Runs the adapter's checks: determinism (same checkpoint and seed twice) and
   whether the inference seed has any effect.
4. Records the adapter's fingerprint, and where it ran (Slurm job id, node, code
   commit, image digest).
5. Writes one JSON result file, atomically, and exits with code 0 if the job
   completed and 1 if it failed.

A crash never propagates: the runner catches it and writes a result with `status: "failed"`, the stage that failed and the traceback, keeping any partial results (for example metrics computed before a later step failed). The only case with no result file is when the process is killed from outside (out of memory, time limit, node fault), which the agent detects through Slurm.

The runner is the same for every adapter. Communication is only through files: the spec comes in, the result JSON goes out.

### Backend

Already partly mentioned in the agent. The backend is built by the agent, that is itself backend-agnostic, since it receives a generic job request from the SeedGuard Azure API (e.g., run adapter ecr in train or eval mode) and hands that job to a configured backend via `--backend <name>`.

**Workflow wise**: `slurm_agent` (host) runs `SlurmBackend`, which calls `sbatch` to launch `singularity exec` (compute node), which runs `runner.run` (inside the `.sif` container) using your repo files bind-mounted from the host.

We have a local and cluster AI-Lab backends. The `SlurmBackend` is our main one, so we focus on it, even though the functioning is the same for the other one. So, `SlurmBackend` translates a batch of experiment seeds into SLURM jobs running inside a Singularity container. It implements a shared `Backend` protocol (with` LocalProcessBackend` as the non-cluster alternative for laptops/Windows).

#### Key design principle: crash-resilience & fixed paths

Every experiment writes to deterministic paths (`workdir/jobs/seedN.*`, where `seedN.sbatch`, `seedN.log`, and `seedN.json` live alongside a frozen `workdir/spec.yaml`). Because job names are also deterministic (`sg-<exp_id[:8]>-seedN`), if the agent crashes or restarts mid-experiment, it can safely recover without re-running completed or active work:
- Already finished: Reuses an existing `seedN.json` that wasn't posted to the API yet.
- Still running/queued: Queries `squeue` to adopt the existing SLURM job ID.
- Not started: Submits a new `sbatch` job.

#### Lifecycle for `run_batch`

1. Freeze configuration: Dumps the experiment spec to `workdir/spec.yaml` so every seed uses the exact same configuration.

2. Reconcile and submit: Checks each seed for an existing job (`_find_queued`) or finished JSON (`seedN.json`). Remaining seeds are queued via `_submit()`, respecting `max_parallel` if set (0 = submit all at once).

3. Poll and cancel: Every `poll_seconds` (default 30s), checks `should_stop()` (cancelling active jobs via `scancel` if the experiment is aborted) and polls `squeue` (`_alive`) to see which jobs are still running.

4. Collect or retry: Once a job leaves `squeue`, reads its exit state and node name from `sacct` (`_final_state`):
    - If `seedN.json` exists, it is treated as the source of truth (even if SLURM reported FAILED).- If `seedN.json` is missing and retries remain (`max_retries=1`), it automatically resubmits the seed with `--exclude=<bad_node>` to avoid retrying on a faulty compute node.
    - Otherwise, it marks the seed as `failed` and points to `seedN.log`.

### API

It is only one API that we refactored into 2 files: one dashboard-facing and the other agent-facing so that the codebase is easier to understand.

#### Dashboard

| Endpoint | Role |
|----------|------|
| `GET /adapters` | List adapter identifiers available in the project |
| `GET /adapters/{name}` | Return the manifest describing an adapter |
| `GET /adapters/{name}/checkpoints` | List of checkpoints an ``evaluate`` run can list: one agent's, or every online one's. |
| `GET /agents` | List agent identifiers available in the project |
| `POST /experiments` | **New:** spec + stopping → validate via **manifest** → `queued` → **202** `{experiment_id}` |
| `GET /experiments`, `GET /experiments/{id}` | Return Status, decisions, results, stability |
| `POST /experiments/{id}/cancel` | Cancel flag for agent heartbeat |

#### Agent (`Authorization: Bearer <token>`)

| Endpoint | Role |
|----------|------|
| `POST /agent/experiments/lease` | Whole experiment + spec + stopping + resources, or **204** |
| `POST /agent/experiments/{id}/heartbeat` | Refresh lease; may return cancel or **409**|
| `POST /agent/experiments/{id}/jobs` | Store one train-seed result JSON (idempotent on experiment/seed/attempt) |
| `POST /agent/experiments/{id}/complete` | Final status + reason |

### Dashboard

There are 2 tabs (more detailed in actual report):
- Runner: can upload a YAML file that would auto-fill the form. The form gives the specs needed to run an experiment.

- Results: lists experiments, can select one. It shows the seed matrix for a given metric, the seed scores over all metrics and a graph of the Lead vs seed spread. The results can be exported in pdf file.

#### About analysis

Spread = Best score - Worst score
Lead = Our score - Baseline score

The user is supposed to fill in the baseline scores.

The **baseline** is the reference model.
So the **seed spread** measures the difference between the best and worst results across your seeds (=*How much does my model's performance fluctuate just because of randomness?*), while the **lead over baseline** is the improvement your model claims compared with a reference model (=*How much better does my model perform than the baseline?*).

Comparing Lead vs spread is asking *Is my improvement large compared with the randomness in my experiments?*

It can tell us different things:
- Scenario A: Lead is much larger than spread => Strong improvement signal, is encouraging evidence that the improvement is meaningful
- Scenario B: Lead is similar to spread => Uncertain, the improvement could potentially be explained by normal training variability.
- Scenario C: Lead is smaller than spread => claimed improvement is smaller than the variation observed across seeds. It is difficult to confidently distinguish the improvement from randomness.

Note that the spread is not enough to conclude statistically anything, a ratio lead/standard deviation could be a useful descriptive indicator. BUT, we should not interpret a ratio above 1, 2, or 3 as proof of statistical significance. The ratio alone doesn't account for sample size or uncertainty in the estimated improvement.

/!\ It would seem that this graph with the comparison Lead vs Spread is dropped since it's not significant enough /!\

**Instead**, we choose to visualise the mean coupled with the std of a given metric, compared with its baseline. So in one graph, it answers :

1. Is my model performing better than the baseline?
2. Is the improvement large compared with the variability across seeds?

Instead of measuring the variability of the new model alone, we measure the improvement over the baseline for each seed is a better take. So computing the improvement for each seed (New model - baseline), then calculate mean improvement, the std and confidence interval. It has been implemented (some additional columns in a table + a graph of confidence interval for each metric).

**We should compare at least 5 seeds to have some statistical significance. Best scenario would be 20-30. For that, we need to modify resources and stopping info in the manifests!**

---
---
---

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

**Workflow inside the cluster**: the agent receives a training or evaluation job from SeedGuard API, it looks up the corresponding image path (pulled beforehand). Then the agent generates and submits a SLURM batch Script (through the backend that the agent just built) to the compute queue. SLURM allocates a compte node with GPU, the job starts the container so the code runs inside container's environment while saving checkpoints back in a Ceph storage mounted on the cluster.

/!\ so (vocabulary wise) 1 SLURM batch script = 1 job = 1 seed  /!\ 

---

Ceph is a free, open-source software-defined storage platform that combines object, block, and file storage into a single distributed cluster on standard hardware

#### A quick word about the setup (=what lives on the cluster)

We use GitHub Container Registry (ghcr.io), coupled with ORAS (OCI Registry As Storage) that treats GHCR like a general-purpose artifact server. It allows us to push and pull arbitrary files like `.sif` container files, `.tar.gz` archives... instead of standard Docker layers.

This replaces the necessity to clone our repo on the cluster (that is not good practice). Instead, we package agent script, training source code, and pre-built container (`.sif` files) into versioned OCI artifacts on `ghcr.io`. Since the GHCR packages are private, `oras login` uses our GitHub Personal Access Token to authenticate and pull them directly onto the cluster.

With this setup, we are able to pull in `$HOME/agent-bundle` all the files, scripts of the repo that the agent needs to call, without having to clone the repo on the cluster.


---
---
---

## Architecture Schema

The whole point of this system is to be **model-agnostic**: it can works with any model (as long as the adapter for it has been fully implemented). Thus making it scalable (as many models as we want) and very usable (a contributor could implement an adapter for its own personal model).

| Place	| Process | What it does |
|----------|------| -------------|
| Streamlit Cloud | HTTPS | Host the dashboard (frontend) |
| Azure |	FastAPI + Postgres |	Queue, lease, heartbeat, store results. Does not train. |
| Login node | python -m agent.slurm_agent --backend slurm |	Leases work, calls decide(), submits and watches Slurm jobs, posts JSON. |
| Compute node |	sbatch → singularity exec → python -m runner.run |	One train seed, all inference seeds, one seedN.json. |


The table directly above is a recap of the following paragraphs.
### Frontend
#### Dashboard

It runs on Streamlit Community Cloud. It contains no logic and no secrets that matter. It talks only to the API over HTTPS: upload YAML, fill-in form, list experiments, poll for status, draw charts from data from GET /experiments/{id}. If the dashboard host is down, nothing else is affected.


### Backend
#### API + Postgres (Azure)

Stateless HTTP service plus the database. It validates specs (importing only manifests, never executors), stores everything, and holds the lease state. It never contacts the cluster. Its only knowledge of the cluster is what agents post.

#### Agent (cluster login node)

The only component that straddles both worlds. It needs outbound HTTPS to Azure, and local access to Slurm and the shared filesystem. It runs the stopping loop (decide), writes the spec file, submits jobs, polls sacct, reads result files, and posts them (by building the backend notably). It holds almost no state; on restart it rebuilds from the API's finished list, files on disk and Slurm job names. The agent pulls work, decides how many seeds to run, and launches one containerized SeedGuard runner job per seed — adapters never talk to Slurm or Azure.

#### Slurm and GPU nodes

Slurm is the cluster's own scheduler, not run by us. For each seed it starts `singularity exec ... python -m runner.run`. Inside the container: the runner loads the adapter named in the spec, which runs ECR as a subprocess, computes metrics and writes one JSON file. The node never contacts Azure or the agent.

#### Shared filesystem

The only channel between agent and node: spec.yaml in, seedN.json out, plus logs and checkpoints.


**What lives where, by data type:**

| Data	             | Where     |
| :----------------- | :-------- |
|Specs, experiments, results, decisions, ledger |	Postgres on Azure |
|Spec file for a run, result JSON, logs |	Shared filesystem on the cluster |
|Checkpoints (large)	| Shared filesystem on the cluster, referenced by hash |
|Images (.sif) |	Shared filesystem on the cluster |
|Manifests (rules, resources) | In the code; copied into experiments at creation |
|Tokens	| Azure app settings and the agent's environment |


#### RECAP SCHEMA

![overview design](./overview_architecture.drawio.png)


---
---
---
## Workflow
### Life cycle of an experiment

UML state machine diagram: statuses for an experiment

![uml diagram state machine](./uml_state_machine_diagram.drawio.png)



### One flow, end to end
1. Upload a YAML in Streamlit and/or fill in the form.
2. It parses it and calls POST /experiments.
3. The API validates (spec, then manifest), inserts the specs row (or reuses the hash) and an experiments row with the manifest's rule and resources, status queued.
4. The agent's next lease call (every ~30 s) claims it with a locking query and gets the spec, rule, resources and any finished seeds. Status becomes running.
5. The agent calls decide(), writes spec.yaml, submits one sbatch per seed and polls.
6. Each node runs the runner, which writes seedN.json and exits.
7. The agent reads each file as it appears and posts it. The API inserts an experiment_jobs row.
8. When the batch is finished the agent runs decide() again: another batch, or stop.
9. The agent posts complete, the API sets the final status, completed_at and stop_info.
10. Streamlit, polling GET /experiments/{id}, shows the seed matrix and stability, as well as other stats, and you can read the decisions that explain why it stopped.


/!\ Some workflow explanations are dispersed in the document for very specific parts. Especially in the paragraphs AI-Lab and Basckend, that explain what happens between steps 4 and 5. /!\

## File map (quick jump)


```
agent/slurm_agent.py            # lease loop + API client
runner/run.py                   # one seed → JSON
src/api/main.py                 # FastAPI routes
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


## 3 main axes

For each axis: what the project set out to do (the use cases of the first
architecture proposal), what is implemented, and what is missing.

### Scalability

**Goal.** Run many experiments, on several clusters and for several model
families, without changing the core system. Make the scheduler's actions visible.

**Implemented**

- **Several agents.** Each cluster runs its own agent. The `agents` table is a
  registry (adapters supported, checkpoints present, last call), and
  `experiments.target_agent` pins an experiment to one agent (NULL = any agent).
  Experiments are claimed with a locking query (`FOR UPDATE SKIP LOCKED`), so two
  agents never take the same one and several experiments run at the same time.
- **Parallel seeds.** The seeds of one batch are submitted to Slurm at once and run
  in parallel, up to the agent's `max_parallel`. Training dominates the cost
  (about 3 h 45 min per ECR seed), so this is where time is saved.
- **Adaptive number of seeds.** The scheduler stops as soon as the scores are stable,
  so a stable model needs fewer trainings than the full seed list.
- **Model-agnostic by construction.** The runner command is identical for every
  adapter, results are stored as an opaque JSON blob, and the adapter's resources
  and stopping rule live in its manifest. A new model family is a new adapter folder
  and image (`manifest.py`, `executor.py`, `.def`), plus `--image <adapter>=<path>`
  on the agent. The agent, the API, the scheduler and the database schema are not
  touched. Three adapters exist: `dummy`, `ecr`, `distilbert`.
- **Crash tolerance.** Leases, heartbeats and fixed job names and paths let a
  restarted agent adopt running jobs. A dead agent's experiment is re-queued
  automatically, and results already posted are not lost. A seed lost to a node
  fault is retried once on another node.
- **Cluster stays closed.** Agents pull work, so adding a cluster needs no inbound
  network access and no change in Azure.
- **Easy deployment on a new cluster.** The agent, source and images are shipped as
  versioned artifacts on `ghcr.io` (ORAS), so nothing is cloned on the cluster.

**Limits and ideas**

- The scheduler's actions are only partly visible. The `experiment_decisions` table
  was dropped, so `stop_info` records the final decision and the per-batch "run"
  decisions are lost. The original use case ("see the scheduler's actions") is
  therefore only partly met. Restoring an append-only decisions table is the
  smallest fix.
- A batch is waited on as a whole, so one slow seed leaves the other GPUs idle
  before the next decision. Rolling decisions would fix it at the price of harder
  logic. Rolling decisions is liked:
  ```
    decide → run seeds 1,2,3
    seed 1 finishes → decide (with 1 result, 2 still running) → maybe launch seed 4 right away
    seed 2 finishes → decide → ...
  ```
- Cluster quotas (for AI-Lab, 8 active jobs and 8 GPUs per user) bound the
  parallelism, not the software.
- Agent selection is by adapter and optional pinning only. There is no
  load-aware routing between agents.
- Not implemented: model-selection stability (several configurations, successive
  halving, 19 trainings instead of 30 in the example) and early stopping inside a
  training. The `on_epoch` hook exists in the adapter contract but nothing drives
  it yet.
- One API instance and a single Postgres, with no connection pooling.
  Sufficient for a small number of agents, not designed beyond that.

### Usability

**Goal.** A researcher should be able to test the seed robustness of a model
without knowing the infrastructure: describe an experiment, run it, read the
results, export them.

**Implemented**

| Use case | Status |
|---|---|
| Upload a hyperparameter file | YAML upload auto-fills the form in the Runner tab |
| Pick or remove metrics | form, restricted to the metrics the adapter declares valid (from its manifest) |
| Test different models | choose an adapter and backbone; the API exposes manifests so the dashboard adapts |
| Seed matrix | Results tab: train seeds × inference seeds for a chosen metric |
| Statistics | scores per seed over all metrics, mean and standard deviation, stability verdict, and improvement over a user-supplied baseline with a confidence interval |
| Export | figures and results exported as PDF |
| Automatic check of the input | two levels: the schema (types, unknown keys, duplicate seeds) and the manifest (adapter, backbone, hyperparameter names, metrics). Errors come back as 422 before anything is queued |

Other usability features:

- Live follow-up: experiment status, decisions and results are polled from the API.
- Cancellation from the dashboard, for queued and running experiments.
- A failed seed is a result with its stage and traceback, not a silent hole in the
  matrix.

**Statistical reading of the results**

- The seed-spread versus lead-over-baseline graph was dropped, because the spread of
  a few seeds is not a reliable uncertainty estimate. It is replaced by the per-seed
  improvement over the baseline (new model − baseline), summarized by its mean, its
  standard deviation and a confidence interval.
- These numbers are descriptive. Statistical weight requires enough seeds: at least
  5, ideally 20 to 30. The current manifests do not allow that for expensive models
  (for example the ECR cap on seeds), so `stopping` and `resources` must be adapted
  before a real study.
- The stability verdict is the relative standard deviation of the per-seed scores
  against a threshold. It measures spread, and does not shrink as seeds are added.
  The architecture document asks for a bound on the uncertainty of the mean, which
  is the natural next version of the rule.
- The stopping rule belongs to the adapter. A user cannot change it per experiment
  (a deliberate choice for now, to keep the rule fixed before any result is seen).

**Missing**

- A per-seed view: for each seed, the adapter, hyperparameters (batch size, masking
  enabled or not, etc.) and configuration it was trained on, stored per seed in the
  database. Today a seed can be read only through its experiment's spec.
- Planned statistics from the proposal that are not in the dashboard [to confirm]:
  variance decomposition (training versus inference seeds), rank stability,
  best-of-k inflation.
- No user accounts, so experiments are not separated per person.
- Export is limited to PDF. There is no verifiable export bundle yet (see Security).
- Cannot create its own metrics and adapters...

### Security

**Goal.** Make reported results trustworthy and auditable: anyone should be able to
check which configuration, code and image produced a number, and that nobody
changed the record afterwards.

**Implemented**

*Access and isolation*

- **Agent tokens.** Every agent call carries a bearer token, checked with a
  constant-time comparison. An unregistered agent cannot lease work or post results.
  **[complete the "TBD" bullet in your text, e.g. what happens to a revoked or
  expired token]**
- **No inbound access to the cluster.** The API can only be polled, never push.
- **Lease ownership.** Every write by an agent is checked against the current lease
  holder. A stalled "zombie" agent whose lease expired gets 409 and drops the
  experiment, so two agents cannot corrupt one run.
- **The agent does not trust the API.** It re-validates the spec, parses the
  experiment id as a UUID, casts seeds to integers, writes the spec to a file
  instead of a shell string, validates resource strings, and can restrict
  `data_path` to an allowed root.
- **Containers.** Jobs run in Singularity images, without root escalation inside
  the container. SIF files can be cryptographically signed, which would give
  immutability and accountability for the image **[say whether it is actually signed
  them; if not, present it as a possibility]**.

*Auditability*

- **Content-addressed specs.** A spec is stored once, identified by the hash of its
  canonical form, and never updated.
- **Rule snapshot.** `stopping` and `resources` are copied into each experiment at
  creation. A later manifest edit cannot change a running or past experiment, which
  makes the stopping rule effectively pre-registered.
- **Append-only results.** Job rows are never updated, retries are separate
  attempts, and the unique key makes network retries idempotent.
- **Provenance in every result.** The runner records the Slurm job id, node, code
  commit, whether the code was modified (dirty flag), the image digest, the
  adapter's fingerprint, the checkpoint hash and the split hash.
- **Determinism check.** The same checkpoint and seed are evaluated twice. A
  difference reveals hidden randomness, which is itself a finding about the model.
- **Hash-chained ledger.** `src/db/ledger.py` appends a SHA-256 entry (previous hash,
  payload, timestamp) when a job result is saved. The entry and the result are
  written in one transaction, and a duplicate submission adds no entry. Altering a
  past entry breaks every later hash.

*Ledger and anchor*
c.f report directly 

**Not implemented**

- **Verifiable exports.** Exports carry no manifest of the ledger entries they were
  computed from, and there is no verifier script.
- **Dashboard-facing routes** have no authentication or user ownership. Only the
  agent routes are protected.
- Secrets are kept in environment variables and app settings. There is no rotation
  mechanism.
