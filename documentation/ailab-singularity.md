# How to run Singularity on the AAU AI-Lab

Practical notes from using SeedGuard on `ailab-fe01` (frontend) and `ailab-l4-*` (GPU nodes).

---

## 1. Important lab facts

| Fact | What it means for you |
|------|------------------------|
| Singularity is **not** on the frontend | `singularity` fails on `ailab-fe01`. It exists on compute nodes (`/usr/bin/singularity`, CE 4.5.x). |
| No `module` system on the frontend | Do not expect `module load singularity`. |
| Prefer **`sbatch`** over interactive **`srun`** | `srun` often fails with `Error generating job credential`. Batch jobs work. |
| Jobs may sit in `PD (BeginTime)` | Slurm often delays start by ~2 minutes (`EligibleTime = SubmitTime + 2 min`). Wait. |
| Home is under Ceph | e.g. `/ceph/home/student.aau.dk/<user>` — use `"$HOME"/...`, not `/home/%u/...`. |
| Do **not** `apt install singularity` | Not allowed / wrong install for this site. |

Check you are on the frontend:

```bash
hostname   # expect something like ailab-fe01
```

Confirm Singularity on a node (may hit the same `srun` credential issue; if so, skip and use `sbatch` below):

```bash
srun bash -lc 'hostname; singularity --version'
```

---

## 2. One-time setup

### 2.1 Get SeedGuard on the lab

GitHub **rejects account passwords** for `git clone`. Use a **Personal Access Token** as the password, or SSH keys.

```bash
cd ~
git clone https://github.com/louis-mgn/SeedGuard.git
cd SeedGuard
git fetch origin
git checkout fix/functional_slice
git pull origin fix/functional_slice
```

### 2.2 Output directory

```bash
mkdir -p "$HOME/sg-out"
```

---

## 3. Build an image (must run on a compute node)

Example: dummy image used for Option 2 Step 3.

**Do not copy files into `/tmp` in `%files`** — on this lab they disappear before `%post`. SeedGuard’s `scripts/dummy.def` installs requirements from `/app/...`.

Submit a **batch** build (paths use your real `$HOME`):

```bash
cat > "$HOME/build_dummy.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=sg-build-dummy
#SBATCH --output=${HOME}/sg-out/build-dummy-%j.out
#SBATCH --error=${HOME}/sg-out/build-dummy-%j.err
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=l4

set -x
cd "\$HOME/SeedGuard"
rm -f "\$HOME/dummy.sif"
singularity build --fakeroot "\$HOME/dummy.sif" scripts/dummy.def
ls -lh "\$HOME/dummy.sif"
EOF

sbatch "$HOME/build_dummy.sh"
```

Watch the job:

```bash
squeue -u "$USER"
# after EligibleTime (~2 minutes), when it finishes:
ls "$HOME/sg-out"/build-dummy-*.out
cat "$HOME/sg-out"/build-dummy-*.out | tail
ls -lh "$HOME/dummy.sif"
```

---

## 4. Run a container job (dummy smoke)

`/out` exists **only inside** the container (bind of `$HOME/sg-out`). On the host, list `$HOME/sg-out`, never `ls /out`.

```bash
cat > "$HOME/run_dummy.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=sg-dummy
#SBATCH --output=${HOME}/sg-out/dummy-%j.out
#SBATCH --error=${HOME}/sg-out/dummy-%j.err
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=l4
# Dummy does not need a GPU. Add #SBATCH --gres=gpu:1 only for ECR later.

set -x
echo "host=\$(hostname) home=\$HOME"
ls -l "\$HOME/dummy.sif" "\$HOME/SeedGuard/tests/dummy_linear.yaml"

singularity exec \\
  --bind "\$HOME/SeedGuard:/app" \\
  --bind "\$HOME/sg-out:/out" \\
  --pwd /app \\
  "\$HOME/dummy.sif" \\
  python -m runner.run /app/tests/dummy_linear.yaml \\
    --train-seed 1 --out /out/seed1.json

echo "runner_exit=\$?"
ls -l "\$HOME/sg-out"
EOF

sbatch "$HOME/run_dummy.sh"
```

### Wait for BeginTime, then check

```bash
date
squeue -u "$USER" -o "%.18i %.8T %.20R %.20S"
# when the job is gone from the queue:
ls "$HOME/sg-out"
```

Job id is in the log name, e.g. `dummy-928361.out` → id **928361**:

```bash
JOBID=928361   # use your number from ls
sacct -j "$JOBID" -X -P -o JobID,State,ExitCode,NodeList
cat "$HOME/sg-out/dummy-${JOBID}.out"
cat "$HOME/sg-out/dummy-${JOBID}.err"
python3 -c "import json; print(json.load(open('$HOME/sg-out/seed1.json'))['status'])"
```

**Success:** printout is `completed` and `seed1.json` exists.

**Note:** If the batch script ends with `ls /out` on the **host**, Slurm may show `FAILED` even when the runner succeeded. Always `ls "$HOME/sg-out"` on the host. Trust `runner_exit=0` and `seed1.json`.

---

## 5. Inspect a job’s schedule

```bash
scontrol show job <JOBID> | egrep 'JobState|Reason|StartTime|EligibleTime|SubmitTime|Partition|NodeList='
```

Typical pending reason: `BeginTime` until `EligibleTime`.

---

## 6. ECR later (GPU)

Same pattern as dummy, but:

- Build with `scripts/ecr.def` → `~/ecr.sif` (on a node via `sbatch`)
- Use `#SBATCH --gres=gpu:1`
- Add `--nv` to `singularity exec`
- Set `ECR_SRC`, `ECR_RUNS`, `ECR_LAUNCHER=local`, `PYTHONPATH`
- See `documentation/../scripts/option2_step5_ecr.md` and `src/adapters/ecr/PATCHES.md`

Example shape:

```bash
singularity exec --nv \
  --bind "$HOME/SeedGuard:/app" \
  --bind "$ECR_SRC:$ECR_SRC" \
  --bind "$HOME/sg-out:/out" \
  --pwd /app \
  "$HOME/ecr.sif" \
  python -m runner.run /app/tests/ecr_smoke.yaml \
    --train-seed 1 --out /out/ecr-seed1.json
```

(Run that inside an `sbatch` script, not bare on the frontend.)

---

## 7. Quick troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `singularity: command not found` on frontend | Only on compute nodes | Use `sbatch` so the script runs on a node |
| `Error generating job credential` | Broken/restricted `srun` | Use `sbatch` |
| `PD (BeginTime)` | Normal delay | Wait until `EligibleTime` |
| `Could not open ... /tmp/...requirements.txt` | `%files` into `/tmp` | Copy to `/app/...` in the `.def` |
| Log missing under `~/sg-out` | `#SBATCH --output` used `/home/%u` | Use `${HOME}/sg-out/...` |
| Slurm `FAILED` but `seed1.json` is `completed` | Host `ls /out` failed | Ignore; fix script to `ls "$HOME/sg-out"` |
| Git clone password rejected | GitHub blocks account passwords | Use a Personal Access Token or SSH key |

---

## 8. Minimal cheatsheet

```bash
# Frontend: edit scripts, submit jobs, read results
cd ~/SeedGuard && git pull

mkdir -p ~/sg-out
sbatch ~/run_dummy.sh
squeue -u "$USER"
ls ~/sg-out/
cat ~/sg-out/seed1.json | head
```

Singularity itself always runs **on the node**, inside the batch script.
