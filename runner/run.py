"One job per training seed, each result saved to its own file."

import importlib
import json
import sys
import traceback
from pathlib import Path

import yaml


def load_adapter(name):
	module = importlib.import_module(f"adapters.{name}.executor")

	for obj in vars(module).values():
		if isinstance(obj, type) and obj.__module__ == module.__name__ and hasattr(obj, "evaluate"):
			return obj()
			
	sys.exit(f"No adapter class with train() and evaluate() found in {module.__name__}")


"Train with one seed, then evaluate the trained model with every inference seed."
def run_job(adapter, config, train_seed):
	split_seed = config["seeds"].get("split", 0)
	result = {"train_seed": train_seed, "split_seed": split_seed}

	try:
		# Adapters return TrainResult (checkpoint + hash + learning curve).
		# Accept a bare checkpoint dict for older adapter drafts.
		train_result = adapter.train(config, train_seed, split_seed)
		checkpoint = getattr(train_result, "checkpoint", train_result)
		checkpoint_hash = getattr(train_result, "checkpoint_hash", None)
		if checkpoint_hash is not None:
			result["checkpoint_hash"] = checkpoint_hash
		result["metrics"] = {
			str(infer_seed): adapter.evaluate(
				checkpoint, infer_seed, config["metrics"]
			)
			for infer_seed in config["seeds"]["infer"]
		}
	except Exception:
		result["error"] = traceback.format_exc()

	return result


def main(config_path):
	config = yaml.safe_load(Path(config_path).read_text())
	adapter = load_adapter(config["adapter"])
	out_dir = Path("results") / Path(config_path).stem
	out_dir.mkdir(parents=True, exist_ok=True)

	for train_seed in config["seeds"]["train"]:
		result = run_job(adapter, config, train_seed)
		path = out_dir / f"seed{train_seed}.json"
		path.write_text(json.dumps(result, indent=2))
		print(f"seed {train_seed}: {'failed' if 'error' in result else 'done'} -> {path}")


if __name__ == "__main__":
	if len(sys.argv) > 2:
		sys.exit(__doc__)
	default_config = Path(__file__).resolve().parent.parent / "config.yaml"
	main(sys.argv[1] if len(sys.argv) == 2 else default_config)
