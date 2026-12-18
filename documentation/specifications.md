# Architecture proposal

## Disclaimer 

**This was the original draft of the project. Kept it for reference.**

## Idea

We want to keep the system model-agnostic, so that different models can be tested out. To this end, we also don't store datasets.

We want a clear separation and distribution of distinct tasks :
- the adpaters never imports the scheduler or the stats
- the stats and provenance (tamper-proffing module) never import adapters, only read stored results
-

## Definition

- **compute budget**: the planned limit of computational resources, time, or money assigned to train a model, to be determined with Juan if we use Slurm, or depends on one's computer
- **checkpoint**: saved snapshot of a model's state at a specific point in time, for instance after a period of training. It includes the model parameters (learned weights and biases), the training metadata (current epoch, batch number, learning rate schedule) and the optimizer state (Momentum and historical update values needed to continue optimization smoothly)
- **epoch**: one complete pass of the entire training dataset through the model.
- **variance decomposition**: The decomposition of a learning algorithm's expected out-of-sample error into bias (error from erroneous assumptions or oversimplification) and variance (error from sensitivity to small fluctuations in the training set)
- **best-of-k inflation attack**: in case we do the prompt axis = lots of variations of a same prompt to get the "best result"
- **container image digest**: A Docker image digest is a unique, cryptographic identifier (SHA-256 hash) representing the content of a Docker image

## First iteration

For our first prototype, we are leaving out the security part, only implementing some metrics, only creating one adapter for one model family (and potentially only one model). In order to code multiple models in one adapter, a registry structure should be use for the specific code (different models of a same family using different libraries). In the adapter folder, `backbones.py` implements a class for each model with the specfic parts (eg : init (starting weights), forward (predictions) and grad (gradients))

## Aims

In the initial proposal, there's 2 kind of comparison/evaluation to be made.
It is easier to first implement the case 1 before complexifying the scheduler to do it on multiple configurations at the same time.

### Evaluation stability (case 1)

1 config + looking for **how much its reported metrics changes with the seed**. It is where the training x inference seed matrix (with variance decomposition and best-of-k inflation attack) can be directly applied.

The seed matrix refers to the following example :
    5 training seeds × 5 inference seeds = 5 trained models, 25 evaluations

**Worth bearing in mind : training seed produces a checkpoint and inference seed only affects what happens when you evaluate that checkpoint, so 5 checkpoints 5 times each in this example (training axis is where we save cost while inference axis is cheap and can be run in full)**

### Model-selection stability (case 2)

Several configs + question is **whether the config that looks best is actually the best** since "seed variation can change which parameter configuration looks best".

## Raw list of use cases
*c.f the use cases specification word file (to be completed)*

- usability :
    - upload hyperparemeter file
    - pick/remove metrics
    - testing out different models
    - see stats :
        - seed matrix (=heatmap where rows are training seeds, columns are inference seeds and each cell is one metric, allow to study variation)
        - to be determined
    - export stats/figures/report of it
    - auto-check of hyperparameter correct format

- security (tamper-proofing) :
    - pre-registration (experiment spec wrtitten down in a ledger after hashing)
    - logging (every run, failed and killed ones, is a ledger entry, Each entry holds the config hash, seed, code commit, container digest, dataset hash, metrics, checkpoint hash, and the previous entry's hash (signed with the worker's key if authentification system is implemented))
    - external anchor (periodically publish the chain's root hash somewhere you can't edit such as a signed timestamp or a public git tag, to prevent the one who controls the server to rebuild the whole chain)
    - exports ship with a manifest of the ledger entries it was computed from (a signature and a small verifier script) so that anyone can check that the numbers match the chain

- scalability :
    - see the scheduler's actions

## Starting metrics chosen

*depends on the model chosen, but since we do the recommender systems family, some are common to all :*

*To do: give the definition of the metrics*

- AUC (area under the curve) : area under the curve ROC (Receiver Operating Characteristic) : measures how well the model separates items the user liked from items they didn't. Take a random positive item and a random negative item: AUC is the probability that the model gives the positive one the higher score. It looks at the whole ranking, not only the top, and in recommenders it is often computed per user and averaged
- R@k (Recall at k) : Take the top k items recommended to a user. Recall@k is the fraction of the user's relevant items (in the test set) that appear in those k.
- RT@k (?)
-

## Layered architecture proposed

3 layers :
- control plane decides what to run and judge the results, only one to communicate with the dashboard
- The execution plane trains and evaluates the models
- The storage layer keeps the relevant data

![archi](/documentation/seedguard_architecture_overview.png)

### Dashboard

It is the web interface, features the use cases concerning the usability. It has no logic on its own, only calls the API and display results.

### Control plane
#### Experiment spec

It is the API, the entry point. **Receives the user's files (hyperparameter, seed list if we choose to give them instead of generating them "randomly", chosen metrics, compute budget if given and not hardcoded somewhere)**.
Has to check the validity of the files, then stores it as "one experiment" (in database and artifact storage).
Can return the results of a given experiment.
Refine its use

#### Scheduler

Decides which training runs to start, in what order, and which to stop early.

Especially useful in case 2 scenario (multiple configs of a model). If we have 6 configs and 5 seeds, it's **30 trainings** that can take hours/days each.

So, allocates more "effort" to the configs the most promising.
Processus could look like (e.g 6 configs, 5 seeds) :
- Train every config with only 2 seeds (=**12 trainings**)
- look at the results, stop the 3 worst configs
- add one more seed to the 3 remaining, (=**12+3=15 trainings in total**) evaluate and stop the worst one
- add the 2 last seeds for both of the configs still active (**=15+4=19 trainings in total**)
- Finally compare the resuts of the 2 configs across the 5 seeds and we get the best one

And that **in 19 trainings instead of 30.**
The Scheduler should also do:
- early stopping inside a training (if learning curve at epoch 5 is far lower than the others, kills it without waiting)
- parallel work (sends many jobs at the same time to the cluster, up to the budget limit defined)
- Inference seeds are cheap, so for each trained model it simply runs all 5 inference seeds.

**Note the early stopping can be tricky, possible to make the wrong conclusion by evaluationg too soon**

For case 1 scenario (first implemented), the idea can be to not choose the number of seeds in advance. You train a few, check how much the scores differ, and add more only if you are still unsure.
- before starting, fixing the rules :  minimum and maximum number of seeds, precision (uncertainty on the mean smaller than .005)
- Run a first batch of training seeds, all in parallel on the cluster, each trained model is evaluated with all its inference seeds.
- until reaching the max nb of seeds or in the target interval, launch next batch of seeds

We can also implement the early stopping in that scenario

#### Stats engine

Takes the finished results and computes the numbers : variance split, rank stability, confidence intervals, etc
Shoulb probably return data structures that can be easily/directly turned into charts.

#### Ledger

It is a hash-chained logbook: each entry stores the previous entry's hash, so
changing an entry breaks the chain. A separate checkpoint workflow signs the
latest chain head and timestamps the checkpoint with OpenTimestamps. Signatures
are on checkpoints, not individual entries; ledger verification and signed
export bundles are not implemented yet.

A ledger entry records the adapter name, the library version (model used), the git commit, and the container image digest, through the `fingerprint()` method of the adapter.

The runner captures adapter provenance before starting a job and stores it in a
versioned fingerprint envelope. If collection fails, the run continues with an
explicit `unavailable` status and error. The database writer in
`src/db/ledger.py` appends a SHA-256 hash-chained entry with the job result in
the same transaction. Experiment creation records the spec and config hash as
`EXPERIMENT_PREREGISTERED`; job entries include the responsible agent. Cancellation
requests and terminal experiment states are logged, including queued experiments
cancelled immediately and running experiments cancelled after lease expiry.
Expired worker leases create a `LEASE_EXPIRED` event; because the worker may have
died before reporting its active seed or fingerprint, those fields are marked
unknown rather than recorded as a fabricated failed run. Duplicate job submissions
do not add another entry.

The `ledger-checkpoint.yml` workflow signs the latest ledger head with Ed25519
and timestamps the checkpoint manifest using OpenTimestamps. It runs every 12
hours and can also be dispatched after cancellation, terminal completion, or
lease-recovery events. Manifests, signatures, public keys, and `.ots` proofs are
stored in the private GitHub repository under `ledger-checkpoints/`. The private
Ed25519 signing key is stored as an Azure Key Vault secret and retrieved by the
GitHub Actions workflow through OIDC; it is not stored in PostgreSQL, Git, or
GitHub Actions secrets. The workflow runner receives the key at runtime to sign
the manifest.
OpenTimestamps proofs may remain pending until a Bitcoin block confirms them.
Ledger verification and a public read/export API are not implemented yet.

Conceptual ledger entry format (the runtime payload is smaller)
```json
{
  "index": 7,
  "type": "RUN",  //can be PREREGISTRATION (before any job start), RUN, ABORTED/FIALED, VERDICT
  "experiment_id": "exp12",
  "prev_hash": "sha256:9f2c...e1",
  "timestamp": "2026-10-07T14:32:05Z",

  "run": {
    "job_id": "exp12-cfgA-seed3",
    "config_hash": "sha256:41ab...c9",
    "train_seed": 3,
    "split_seed": 0,
    "infer_seeds": [1, 2, 3, 4, 5],
    "status": "completed"
  },

  "provenance": {
    "adapter": "recsys",
    "backbone": "BPR",
    "library": "recbole==<version>",
    "git_commit": "a1b2c3d",
    "container_digest": "sha256:77de...02",
    "dataset_hash": "sha256:ab12...f0",
    "split_hash": "sha256:5c6d...a8",
    "determinism_check": "passed"
  },

  "results": {
    "checkpoint_hash": "sha256:e3f4...19",
    "metrics": {
      "ndcg@10": [0.312, 0.311, 0.313, 0.312, 0.310],
      "recall@10": [0.201, 0.200, 0.202, 0.201, 0.199]
    }
  },

  "entry_hash": "sha256:c0de...5a",
  "signature": { "alg": "ed25519", "key_id": "worker-03", "value": "base64..." }
}
```

### Execution plane

**Models never run inside the system's own server. The scheduler submits jobs to a GPU cluster.**

Each job is a container with a fixed entrypoint, run by the job runner. SeedGuard only talks to the model through a small **contract**:
- `train(config, train_seed, split_seed)` returns a checkpoint plus its learning-curve metrics.
- `evaluate(checkpoint, infer_seed)` returns a dictionary of metric values that can be used that the stats engine.

#### Job runner

The program that runs on the GPU cluster.

#### Adapters (Crucial component)

Each model family gets an adapter that implements this contract and declares which metrics make sense for it. Acts as a translator between SeedGuard and each model family. Each one implements the same two functions, train(...) and evaluate(...), and declares which metrics are valid for it. To support a new model, you write a new adapte

Has 4 jobs :
- Load a model and data using the user's config. It reads the hyperparameters (learning rate, embedding size, etc.) and the dataset.
- Control every random source from the seeds it receives.
- Compute the metrics that are valid for this model family
- Return a standard result

Example of the code for a contract (= class Adapter)
``` python
 class Adapter:
    name: str
    valid_metrics: list[str]          # what the dashboard may offer
    stochastic_sources: dict          # e.g. {"train": [...], "infer": [...]}

    def train(self, config, train_seed, split_seed) -> TrainResult:
        """Returns checkpoint path/hash + learning curve."""

    def evaluate(self, checkpoint, infer_seed, metrics) -> dict:
        """Returns {metric_name: value}."""

    def fingerprint(self) -> dict:
        """Goes into the ledger, Library versions, git commit, dataset hash, GPU determinism flags."""
```

For each family, the adapter must say which sources of randomness exist and which seed controls each one. For instance,
- the training seed for weight initialization, data order/batching, training-time sampling
- the infer seed for evaluation sampling, generation

**Attention point:  we might need to consider other seeds such as the split seed, except if we hardcode it and the infer seed but, tracked separately, for a simulated user/LLM judge**

To be complete, the adapter can also run a determinism check: evaluate the same checkpoint twice with the same seed. If the numbers differ, there is hidden randomness (for example non-deterministic GPU operations), and the system flags it. It also detects when the inference axis has no effect, such as full-ranking recommender evaluation.

Not sure how but for the scheduler early stopping featuren the adpater has to expose partial results (validation metrics per epoch), in addition of the final one.

Typical tree structure of one adapter folder
```
adapters/recsys/
├── manifest.py       # light: backbones, params, metrics, stochastic sources, config translation
├── executor.py       # heavy: train / evaluate / fingerprint (imports RecBole, the real library)
├── seeds.py          # used by the executor, maps train/split/infer seeds to the library's
├── data.py           # used by the executor
├── determinism.py    # checks and GPU flags
├── Dockerfile        # 1 dockerfile to create an image that will be send to the cluster if compatible
├── __init__.py
└── requirements.txt  # the libraries needed by the model(s) inside the adapter
```

**Manifest** : pure Python with no heavy imports. It holds the supported backbones, allowed parameters, valid metrics, the stochastic sources, and the config translation. It is used by the API, the dashboard and the scheduler.

**Otherwise, the issue was that the control plane** can't simply import the full adapter.

`config_map.py` becomes part of `manifest.py`. A simple rule keeps the separation clean and is easy to test: `manifest.py` must never import the wrapped library

Example of the `adapters/recsys/config_map.py`
```python
BACKBONES = {
    "BPR":    {"recbole_model": "BPR",    "allowed_params": ["embedding_size", "learning_rate"]},
    "NeuMF":  {"recbole_model": "NeuMF",  "allowed_params": ["mf_embedding_size", "mlp_hidden_size", "learning_rate"]},
    "SASRec": {"recbole_model": "SASRec", "allowed_params": ["hidden_size", "n_layers", "learning_rate"]},
}

def to_library_config(spec):
    entry = BACKBONES[spec["backbone"]]          # fails clearly if unsupported
    cfg = {"model": entry["recbole_model"]}
    cfg.update({k: v for k, v in spec["hyperparameters"].items()
                if k in entry["allowed_params"]})
    return cfg
```

**The model code lives inside the container image.** The Dockerfile for the recommender adapter installs the library at a pinned version

Each adapter should know how to load the associated dataset, bundling datasets would bloat the repo and we have to think about the reusability (see design decision) : the point of the system is that a team can test its own pipeline, which usually means its own data.

For well-known datasets, the adapter can download them itself from the official source (RecBole, CRSLab and Hugging Face all have loaders). For private or custom data, **the user gives a path in the YAML file input**.

**Attention point: if the cluster node does not have access to the Internet, then code `scripts/prepare_data.py` that runs once on a machine with access, and puts the data on the shared filesystem. Jobs then read from that location.**

For the security part : Before the first run, SeedGuard hashes the dataset files and records that hash in the pre-registration entry. If someone changes the data afterwards, the hash no longer matches. Note also that the **data-split should be saved as an artifact and hashed, so every run can be tied to the exact partition it used**.

### Storage (To be refined)
#### Metadata DB

Stores configs, seeds, metric values, job status, and the ledger entries.

#### Artifact store

Stores the large files (checkpoints, generated dialogues, logs). A folder or S3-like storage, referenced by hash.

#### External anchor

A copy of the ledger's latest hash placed somewhere the system's owner cannot edit (a timestamp service or a public git tag)

## Possible tree structure

Based on the precedent section's layered architecture,

```
seedguard/
├── README.md
├── pyproject.toml
├── docker-compose.yml          # API + DB + dashboard for local use
│
├── src/
│   ├── api/                    # Experiment spec / API
│   │   ├── main.py             # FastAPI app
│   │   └── routes/             # experiments, runs, results, export
│   ├── spec/                   # schema + validation of uploaded files
│   │   └── schema.py
│   │
│   ├── scheduler/              # Scheduler
│   │   ├── halving.py          # successive halving logic
│   │   ├── stopping.py         # sequential stopping rules
│   │   ├── cost_model.py       # time / resource model
│   │   └── backends/           # where jobs are sent
│   │       ├── local.py        # ATTENTION : there is a separation of logic between this file, the API (main), the scheduler and the runner !!
│   │       └── slurm.py
│   │
│   ├── stats/                  # Stats engine
│   │   ├── variance_decomp.py  # training vs inference seed
│   │   ├── rank_stability.py
│   │   ├── paired_tests.py
│   │   ├── verdict.py          # traffic-light logic
│   │   └── adversary_sim.py    # best-of-k inflation
│   │
│   ├── provenance/             # Ledger
│   │   ├── ledger.py           # hash chain
│   │   ├── signing.py
│   │   ├── anchor.py           # external timestamp / publish
│   │   ├── export_bundle.py    # figure + manifest + signature
│   │   └── verify.py           # also usable as a CLI
│   │
│   ├── metrics/                # metric registry
│   │   ├── registry.py         # which metric fits which adapter
│   │   ├── ranking.py          # NDCG, Recall...
│   │   ├── dialogue.py         # success rate, turns
│   │   └── generation.py       # BLEU, empathy, LLM-judge
│   │
│   ├── adapters/               # Adapters
│   │   ├── base.py             # the train/evaluate contract
│   │   ├── recsys/
│   │   ├── crs/
│   │   └── empathy/
│   │
│   └── storage/                # Metadata DB + artifact store
│       ├── models.py
│       └── artifacts.py
│
├── runner/                     # Job runner (separate, light image)
│   └── run_job.py              # loads adapter, runs, signs, reports
│
├── dashboard/                  # Dashboard
│   ├── app.py
│   └── pages/                  # upload, seed matrix, compare, export
│
├── experiments/                # case studies, example specs
│   ├── movielens_bpr.yaml
│   └── ...
├── scripts/                    # slurm templates, setup helpers
├── tests/                      # mirrors src/, plus end-to-end test
└── docs/
```

## Immediate next steps

Be sure for the aims (ask Juan).

First, code `adapters/base.py` and one adapter on the local backend, then `stats/`, then the Scheduler (at this point or later try to connect it to Slurm, see the documentation sent by Juan), then a rudimentary dashboard.

After that, start to implement the security part (`provenance/`) before the system gets too complicated.

## Typical workflow

We start on the dashboard, (potential sign in), then the user uploads its file that can look like the following example (we could create an auto-selection of metrics/interactive and thus not part of the file).

Rudimentary example of a user's input YAML file :
```yaml
# experiments/movielens_bpr.yaml
adapter: recsys
backbone: BPR             # must exist in recsys/manifest.py
dataset: ml-1m
hyperparameters:
  learning_rate: 0.001
  embedding_size: 64
seeds:
  train: [1, 2, 3, 4, 5]
  infer: [1, 2, 3, 4, 5]
metrics: [ndcg@10, recall@10]
```

**Then it takes the following path :**

```
        BEFORE (control plane, light)                 DURING (container, heavy)

User spec ─► API ─► Adapter manifest                  Job runner ─► Adapter executor ─► RecBole
              │      (validate, translate,                 ▲              │
              │       list metrics)                        │              └─► results + signed record
              ▼                                            │
          Ledger (pre-registration) ─► Scheduler ──(job file)
                                          ▲
                                          └── reads manifest (cost, axes, partial results)
```

DURING designs the run time

## Design decision

If someone has a custom model, they should be able to write their own adapter by implementing the three methods, without touching the rest of SeedGuard. This is also what makes the system reusable, which the proposal asks for.

## Possible stack

Basically only Python
Streamlit for the frontend
(guess that we could the fronted in typescript with a framework such as Astro or Next)

PostgreSQL as database for metadata
Docker
