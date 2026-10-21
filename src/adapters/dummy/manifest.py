"""Lightweight capability declaration for the dummy adapter.

This module must stay free of heavy model libraries so the control plane can
import it without pulling in training dependencies.
"""

NAME = "dummy"

# Metrics the dashboard / config may request for this adapter.
VALID_METRICS = [
	"recall@5",
	"recall@10",
	"ndcg@5",
	"ndcg@10",
	"mrr",
	"auc",
]

# Hyperparameters accepted under config["hyperparameters"].
ALLOWED_PARAMS = {
	"epochs": {
		"type": "int",
		"default": 3,
		"description": "Number of dummy training epochs.",
	},
	"top_k": {
		"type": "int",
		"default": 5,
		"description": "Default ranking cutoff when a metric omits @k.",
	},
	"test_ratio": {
		"type": "float",
		"default": 0.4,
		"description": "Fraction of labeled items held out for evaluation.",
	},
}

# Which seed axis controls which random sources.
# Infer is intentionally empty: the dummy ranker is a pure function of the
# checkpoint, so the inference seed does not change scores.
STOCHASTIC_SOURCES = {
	"train": ["item_bias_initialization"],
	"split": ["per_user_label_shuffle"],
	"infer": [],
}


def validate_hyperparameters(hyperparameters: dict | None) -> dict:
	"""Return a normalized hyperparameters dict or raise ``ValueError``."""
	hyperparameters = dict(hyperparameters or {})
	unknown = set(hyperparameters) - set(ALLOWED_PARAMS)
	if unknown:
		raise ValueError(
			f"Unsupported hyperparameters for adapter '{NAME}': "
			f"{sorted(unknown)}. Allowed: {sorted(ALLOWED_PARAMS)}."
		)

	normalized = {
		name: entry["default"] for name, entry in ALLOWED_PARAMS.items()
	}
	normalized.update(hyperparameters)

	epochs = normalized["epochs"]
	if not isinstance(epochs, int) or epochs < 1:
		raise ValueError("'epochs' must be a positive integer.")

	top_k = normalized["top_k"]
	if not isinstance(top_k, int) or top_k < 1:
		raise ValueError("'top_k' must be a positive integer.")

	test_ratio = normalized["test_ratio"]
	if not isinstance(test_ratio, (int, float)) or not (0.0 < float(test_ratio) < 1.0):
		raise ValueError("'test_ratio' must be a float strictly between 0 and 1.")

	normalized["test_ratio"] = float(test_ratio)
	return normalized
