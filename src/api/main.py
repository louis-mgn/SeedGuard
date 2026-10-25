"""
Features the validation of the yaml input, here it skips the the scheduler that has not be implemented yet 
has to be completed to follow the workflow (adapt it to the general advancement)
"""
import sys
import yaml
from pydantic import ValidationError

from seedguard/spec/schema import Spec
# needs to import the runner 

def main(path: str):
    try:
        spec = Spec.from_yaml(path)
        load_adapter(spec.adapter).manifest.validate_spec(spec)   # manifest-level checks
    except (ValidationError, ValueError) as e:
        print(f"Invalid spec file:\n{e}")
        sys.exit(1)

    metric = spec.metrics[0]
    print(f"Seed matrix for {metric} (rows = train seeds, columns = infer seeds)")
    print("train\\infer " + "  ".join(f"{s:>8}" for s in spec.seeds.infer))
    for ts in spec.seeds.train:
        #job = run_job(spec, ts)
        row = "  ".join(f"{job['metrics'][s][metric]:8.4f}" for s in spec.seeds.infer)
        print(f"{ts:>11} {row}   ckpt={job['checkpoint_hash']}")


if __name__ == "__main__":
    main(sys.argv[1])
