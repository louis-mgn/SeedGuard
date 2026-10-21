# SeedGuard
A Scalable, Secure and Usable System for SeedRobustness Evaluation of Deep Learning Pipelines

<<<<<<< HEAD
## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
PYTHONPATH=src python -m runner.run config.yaml
```

`config.yaml` picks the adapter, seeds and metrics. 
Current state runner (21.10.2026) trains one model per training seed and evaluates it with every inference seed. 

Results of runner are saved in `results/<config name>/`, one JSON file per training seed.ain
