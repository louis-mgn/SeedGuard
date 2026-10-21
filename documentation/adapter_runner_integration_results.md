# Adapter + Runner Integration Results

Smoke-test evidence that the dummy adapter works with the job runner.

- **Date:** 2026-10-21
- **Branch:** `feature/adapter-with-runner`
- **Config:** `config.yaml` (`adapter: dummy`)
- **Command:** `PYTHONPATH=src python -m runner.run config.yaml`
- **Adapter tests:** 11/11 passed (`python -m unittest tests.test_dummy_adapter -v`)

## Runner output

```
seed 1: done -> results/config/seed1.json
seed 2: done -> results/config/seed2.json
seed 3: done -> results/config/seed3.json
seed 4: done -> results/config/seed4.json
seed 8: done -> results/config/seed8.json
```

## What each result file contains

One JSON file per training seed, with:

- `train_seed` / `split_seed`
- `checkpoint_hash` (from adapter `TrainResult`)
- `metrics`: map of inference seed → `{recall@5, ndcg@5, mrr, auc}`

## Sample result (`seed1.json`)

```json
{
  "train_seed": 1,
  "split_seed": 0,
  "checkpoint_hash": "57543301f484454869984e634b9445f0f04583883fc363454bc18cc91d32fcbe",
  "metrics": {
    "1": {
      "recall@5": 0.16666666666666666,
      "ndcg@5": 0.08802270752419696,
      "mrr": 0.15873015873015872,
      "auc": 0.4166666666666667
    },
    "2": {
      "recall@5": 0.16666666666666666,
      "ndcg@5": 0.08802270752419696,
      "mrr": 0.15873015873015872,
      "auc": 0.4166666666666667
    },
    "8": {
      "recall@5": 0.16666666666666666,
      "ndcg@5": 0.08802270752419696,
      "mrr": 0.15873015873015872,
      "auc": 0.4166666666666667
    }
  }
}
```

## Observations

- Different **training** seeds produce different `checkpoint_hash` values and metric numbers.
- Different **inference** seeds produce the **same** metrics for the dummy adapter (expected: inference is deterministic; `stochastic_sources["infer"]` is empty).
- Runtime results under `results/` are gitignored; this file is the committed record of the successful smoke test.

## Runner contract note

`adapter.train(...)` returns a `TrainResult`. The runner must pass `train_result.checkpoint` into `evaluate(...)`.
