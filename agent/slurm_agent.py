from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ECR_HOME = Path(os.environ.get("ECR_HOME", Path.home() / "ecr"))
ACTIVE = {"PENDING", "RUNNING", "COMPLETING", "REQUEUED", "SUSPENDED"}
DUMPS = (("rank_dump.jsonl", ""), ("rank_dump_masked.jsonl", "_masked"))


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def shell(*command):
    return subprocess.run(
        command, cwd=ECR_HOME, capture_output=True, text=True, timeout=60, check=False
    )


def sbatch(*args):
    result = shell("sbatch", "--parsable", *args)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip().split(";")[0]


def states(job_ids):
    out = shell("sacct", "-j", ",".join(job_ids), "-X", "-n", "-P", "-o", "JobID,State")
    rows = (line.split("|") for line in out.stdout.splitlines())
    return {r[0].strip(): r[1].split()[0] for r in rows if len(r) > 1 and r[1].strip()}


def score(path):
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    if not rows:
        raise ValueError(f"{path} is empty or truncated")
    pos = [
        r["ranks"].index(r["label"]) + 1 if r["label"] in r["ranks"] else 99
        for r in rows
    ]
    liked = [p for p, r in zip(pos, rows) if r["sent"] == 1]
    likes = [r["score"] for r in rows if r["sent"] == 1]
    dislikes = [r["score"] for r in rows if r["sent"] == 0]
    metrics = {f"R@{k}": sum(p <= k for p in pos) / len(pos) for k in (1, 10, 50)}
    metrics |= {f"RT@{k}": sum(p <= k for p in liked) / len(liked) for k in (1, 10, 50)}
    metrics["NDCG@10"] = sum(1 / math.log2(p + 1) for p in pos if p <= 10) / len(pos)
    metrics["MRR@10"] = sum(1 / p for p in pos if p <= 10) / len(pos)
    metrics["AUC"] = sum((a > b) + 0.5 * (a == b) for a in likes for b in dislikes) / (
        len(likes) * len(dislikes)
    )
    return metrics


def collect(work):
    metrics = {}
    for name, suffix in DUMPS:
        path = work / name
        if path.is_file():
            metrics |= {key + suffix: value for key, value in score(path).items()}
    if not metrics:
        raise FileNotFoundError(f"no rank dumps in {work}")
    return metrics


def submit(job):
    if job.get("mode") == "train":
        seed = job["seed"]
        slurm_id = sbatch("ecr_seed.sh", str(seed), str(job.get("epochs", 5)))
        return slurm_id, ECR_HOME / "runs" / f"seed{seed}_{slurm_id}"
    checkpoint = job.get("checkpoint", "published")
    if checkpoint == "published":
        work, extra = ECR_HOME / "ECR" / "src_emo", ["data/saved/rec/"]
    else:
        work, extra = ECR_HOME / "runs" / checkpoint, []
        if not list(work.glob("save/train*/best")):
            raise FileNotFoundError(f"no checkpoint under {work}")
    return sbatch("ecr_test.sh", str(work), *extra), work


class Agent:
    def __init__(self, api=None, token="", max_jobs=6, interval=30):
        self.api = api
        self.token = token
        self.max_jobs = max_jobs
        self.interval = interval
        self.inflight = {}
        self.queue = []

    def call(self, path, payload=None):
        url = f"{self.api}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                body = response.read()
            return json.loads(body) if body else None
        except Exception as error:
            log(f"{url}: {error}")
            return None

    def next_job(self):
        if self.queue:
            return self.queue.pop(0)
        return self.call("/agent/jobs/lease", {}) if self.api else None

    def report(self, result):
        if not self.api:
            print(json.dumps(result, indent=2))
        elif self.call(f"/agent/jobs/{result['job_id']}/result", result) is None:
            path = ECR_HOME / "results" / f"unsent_{result['job_id']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2))
            log(f"buffered to {path}")

    def start(self, job):
        label = job.get("checkpoint") or f"train seed {job.get('seed')}"
        try:
            slurm_id, work = submit(job)
        except Exception as error:
            log(f"{label} not submitted: {error}")
            self.report(
                {"job_id": job.get("job_id"), "status": "failed", "error": str(error)}
            )
            return
        self.inflight[slurm_id] = (job, work)
        log(f"submitted {label} as {slurm_id}")

    def finish(self, slurm_id, state):
        job, work = self.inflight.pop(slurm_id)
        if job.get("mode") == "train" and state == "COMPLETED":
            self.queue.append({**job, "mode": "evaluate", "checkpoint": work.name})
            log(f"{slurm_id} trained {work.name}, queuing its evaluation")
            return
        result = {"job_id": job.get("job_id"), "slurm_job_id": slurm_id, "state": state}
        try:
            if state != "COMPLETED":
                raise RuntimeError(f"slurm state {state}")
            result["metrics"] = collect(work)
            result["status"] = "completed"
        except Exception as error:
            result["status"] = "failed"
            result["error"] = str(error)
        log(f"{slurm_id} {state} -> {result['status']}")
        self.report(result)

    def run(self, jobs=()):
        self.queue.extend(jobs)
        oneshot = bool(jobs)
        while True:
            while len(self.inflight) < self.max_jobs:
                job = self.next_job()
                if not job:
                    break
                self.start(job)
            if not self.inflight:
                if oneshot and not self.queue:
                    return 0
                time.sleep(self.interval)
                continue
            for slurm_id, state in states(list(self.inflight)).items():
                if state not in ACTIVE:
                    self.finish(slurm_id, state)
            if self.inflight:
                time.sleep(self.interval)


def main():
    parser = argparse.ArgumentParser(description="SeedGuard Slurm agent")
    parser.add_argument("--api")
    parser.add_argument("--token", default=os.environ.get("SEEDGUARD_TOKEN", ""))
    parser.add_argument("--max-jobs", type=int, default=6)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument(
        "--job", help="one job or a JSON list of jobs, instead of polling"
    )
    args = parser.parse_args()

    if not args.api and not args.job:
        parser.error("pass --api to poll, or --job to run jobs locally")

    jobs = json.loads(args.job) if args.job else []
    agent = Agent(args.api, args.token, args.max_jobs, args.interval)
    try:
        return agent.run([jobs] if isinstance(jobs, dict) else jobs)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
