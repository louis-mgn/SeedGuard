# ECR fork patches required by SeedGuard (Mode A)

These are changes in the **ECR source tree** (`ECR_SRC`), not in SeedGuard itself.

## Patch 7 — `rank_dump.jsonl` (required for `_evaluate`)

### Why
SeedGuard recomputes `recall@k`, `recall_true@k`, `ndcg`, `mrr`, and global `auc` from a dump. Without Patch 7 the adapter looks for a file ECR does not write → every job fails with `FileNotFoundError`.

### What to write
During evaluation (`train_rec.py --test` / evaluate_rec phase **1**), append one JSON object per example to a path taken from the environment (default keeps today’s relative path):

```python
# Pseudocode — place next to where rankings are available in evaluate_rec / train_rec --test
import json, os
from pathlib import Path

dump_path = Path(os.environ.get("ECR_RANK_DUMP", "save/redial_rec/rank_dump.jsonl"))
dump_path.parent.mkdir(parents=True, exist_ok=True)
# Truncate once at the start of the eval run, then append per example:
# dump_path.write_text("")  # at start of eval

record = {
    "phase": 1,            # 0=valid, 1=test — SeedGuard keeps phase==1
    "ranks": top_item_ids, # list, deep enough for @50
    "label": gold_item_id,
    "sent": sentiment_label,  # 1 liked / 0 not — for recall_true and AUC
    "score": model_score_for_label_or_positive,
}
with dump_path.open("a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
```

### Contract SeedGuard expects
| Field | Type | Used for |
|-------|------|----------|
| `phase` | int | Filter test (`1`) |
| `ranks` | list | recall / ndcg / mrr @k |
| `label` | id | relevance |
| `sent` | 0/1 | `recall_true`, AUC pos/neg |
| `score` | float | AUC |

### Verify on the cluster
```bash
grep -rn "rank_dump\|ECR_RANK_DUMP" "$ECR_SRC"
# After a tiny --test run:
head -n 2 "$ECR_RANK_DUMP"
```

### Note on AUC
SeedGuard’s `compute_auc` is **global** over dump rows. ECR’s paper-style batch-averaged AUC may differ. Document which one you report; do not mix them.

---

## Related Mode A env vars (set by the adapter / Slurm backend)

| Variable | Meaning |
|----------|---------|
| `ECR_LAUNCHER=local` | Plain subprocess (default for Option 2) |
| `ECR_SRC` | Path to patched ECR `src_emo` |
| `ECR_RUNS` | Root for per-job workdirs |
| `ECR_RANK_DUMP` | Absolute path for this job’s dump |
| `ECR_PYTHON` | Interpreter inside the container |
| `ECR_SIF_SHA256` | Optional digest injected by the backend |
