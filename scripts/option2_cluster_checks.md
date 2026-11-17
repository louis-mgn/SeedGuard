# Step 0 — Five cluster checks (run on the login node)

Do this **before** relying on the agent. Nothing in the repo can pass these for you.

| # | Check | Command / question | Pass |
|---|--------|-------------------|------|
| 1 | Login → Azure HTTPS | `curl -sS -o /dev/null -w "%{http_code}\n" https://<your-app>.azurewebsites.net/docs` | 200 |
| 2 | Slurm accounting | `sbatch --wrap="hostname" --output=/tmp/t-%j.out` then `sacct -j <id> -X -n -P -o JobID,State` | State appears |
| 3 | Shared filesystem | `echo hi > ~/shared_test.txt` then `srun cat ~/shared_test.txt` | prints `hi` |
| 4 | Singularity on a node | `srun --gres=gpu:1 singularity exec --nv <sif> python --version` | version prints |
| 5 | Long-running login process | Ask AI-Lab: tmux/nohup/systemd user OK? | Yes |

- If **1 or 5** fails → Option 2 blocked; use Option 1 (everything on login node).  
- If **2–4** fail → fix cluster assumptions before writing more agent code.
