# Step 5 — ECR Mode A (after dummy works)

**Proves:** same Option 2 pipeline as dummy, with the real ECR model (tiny smoke).

---

## What changed in SeedGuard

| Item | Role |
|------|------|
| `src/adapters/ecr/executor.py` | **Mode A** default (`ECR_LAUNCHER=local`), private workdir, `ECR_RANK_DUMP` |
| `src/adapters/ecr/executor_mode_b_legacy.py` | Snapshot of the old adapter-calls-sbatch code |
| `src/adapters/ecr/workdir.py` | `prepare_workdir` + config-hash run folders |
| `src/adapters/ecr/scoring.py` | Rank-dump scoring (phase=1) |
| `src/adapters/ecr/PATCHES.md` | **Patch 7** contract for `rank_dump.jsonl` |
| `scripts/ecr.def` | Image with torch + pydantic/pyyaml (Python 3.10) |
| `tests/ecr_smoke.yaml` | Already uses `max_train_steps: 20` |

---

## Checklist (cluster)

1. **Apply Patch 7** in `$ECR_SRC` — see `src/adapters/ecr/PATCHES.md`.
2. One-time ECR setup still required: data, DialoGPT/RoBERTa, stage-1 `data/saved/pre/`.
3. Build image (Linux only):

```bash
singularity build --fakeroot ecr.sif scripts/ecr.def
singularity exec ecr.sif python -c "import pydantic, yaml, torch; print(torch.__version__)"
```

4. Hand-run one tiny seed (Mode A):

```bash
export ECR_SRC=$HOME/ecr/ECR/src_emo
export ECR_RUNS=$HOME/ecr/seedguard_runs
export ECR_LAUNCHER=local
export PYTHONPATH=$HOME/SeedGuard

srun --gres=gpu:1 singularity exec --nv \
  --bind "$HOME/SeedGuard:/app" \
  --bind "$ECR_SRC:$ECR_SRC" \
  --bind "$ECR_RUNS:$ECR_RUNS" \
  --pwd /app \
  $HOME/ecr.sif \
  python -m runner.run /app/tests/ecr_smoke.yaml \
    --train-seed 1 --out $HOME/sg-out/ecr-seed1.json
```

5. Agent path (same as Step 4, ECR image):

```bash
python -m agent.option2_agent \
  --api https://... --token "$SEEDGUARD_AGENT_TOKEN" \
  --backend slurm \
  --image ecr=$HOME/ecr.sif \
  --adapters ecr \
  --project-dir $HOME/SeedGuard \
  --workdir $HOME/sg-runs \
  --once
```

**Pass:** `ecr-seed1.json` has `"status":"completed"` and metric keys from the smoke YAML.

---

## Unit tests (no GPU)

```bash
poetry run python -m pytest tests/test_ecr_mode_a.py -v
```

These stub `run_ecr` / filesystem layout; they do **not** replace the cluster smoke.
