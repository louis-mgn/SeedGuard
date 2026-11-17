# Step 3 — Runner CLI + dummy image on a node

**Proves:** Mode A works — `python -m runner.run` inside singularity on a real node.

Existing `run_job` / `load_adapter` behaviour is unchanged; only a CLI entrypoint was added.

---

## 3a. Local CLI smoke (no Slurm, do this first)

From the repo root on your laptop / login node:

```bash
cd /path/to/SeedGuard
export PYTHONPATH=.
mkdir -p /tmp/sg-out
poetry run python -m runner.run tests/dummy_linear.yaml \
  --train-seed 1 --out /tmp/sg-out/seed1.json
echo $?   # expect 0
python -c "import json; print(json.load(open('/tmp/sg-out/seed1.json'))['status'])"
# expect: completed
```

PowerShell:

```powershell
$env:PYTHONPATH = "."
New-Item -ItemType Directory -Force -Path "$env:TEMP\sg-out" | Out-Null
poetry run python -m runner.run tests/dummy_linear.yaml --train-seed 1 --out "$env:TEMP\sg-out\seed1.json"
Get-Content "$env:TEMP\sg-out\seed1.json" | Select-String status
```

---

## 3b. Build `dummy.sif` (on a machine with Singularity)

From the **repo root**:

```bash
singularity build --fakeroot dummy.sif scripts/dummy.def
# or, if fakeroot is unavailable and you have docker:
# docker build -f src/adapters/dummy/Containerfile -t seedguard-dummy:latest .
# singularity build dummy.sif docker-daemon://seedguard-dummy:latest
```

Sanity:

```bash
singularity exec dummy.sif python --version
singularity exec dummy.sif python -c "import pydantic, yaml, numpy; print('ok')"
```

---

## 3c. Hand-run on a compute node (the real Step 3 proof)

```bash
mkdir -p ~/sg-out
# Put the sif somewhere both login and nodes can see, e.g. $HOME
srun --gres=gpu:1 singularity exec --nv \
  --bind "$HOME/SeedGuard:/app" \
  --bind "$HOME/sg-out:/out" \
  --pwd /app \
  $HOME/dummy.sif \
  python -m runner.run /app/tests/dummy_linear.yaml \
    --train-seed 1 --out /out/seed1.json
```

If the image already contains the code (`%files` bake), you can omit the SeedGuard bind and use paths inside the image.

**Pass:** `~/sg-out/seed1.json` exists with `"status": "completed"`.

If it fails, the traceback names the missing piece (Python version, package, bind path) — fix that before Step 4 (agent).

---

## Notes

| Item | Detail |
|------|--------|
| Image Python | 3.12 (dummy does not need 3.14; ECR image is a later step) |
| `PYTHONPATH` | `/app` inside the image; `.` for local poetry runs |
| Old `Dockerfile` | Left as historical comments; use `Containerfile` / `scripts/dummy.def` |
| GPU | Dummy does not need a GPU; `--gres=gpu:1` only mirrors the real Slurm path |
