from src.spec.schema import Spec


def print_matrix(spec: Spec, jobs: dict) -> None:
    metric = spec.metrics[0]
    print(f"\nSeed matrix for {metric} (rows = train seeds, columns = infer seeds)")
    print("train\\infer " + "  ".join(f"{s:>8}" for s in spec.seeds.infer))
    for train_seed, job in jobs.items():
        if job["status"] != "completed":
            print(f"{train_seed:>11}   FAILED (see the results file)")
            continue
        row = "  ".join(
            f"{job['metrics'][str(s)][metric]:8.4f}" for s in spec.seeds.infer
        )
        print(f"{train_seed:>11} {row}   ckpt={job['checkpoint_hash']}")
