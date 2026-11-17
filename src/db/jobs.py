from psycopg.types.json import Jsonb
from src.db.experiments import EXPERIMENT_ID


def save_jobs(connection, spec_id: str, jobs: list[dict]) -> None:
    with connection.cursor() as cursor:
        cursor.execute("DELETE FROM job_results WHERE spec_id = %s", (spec_id,))
        for job in jobs:
            cursor.execute(
                """INSERT INTO job_results
                    (spec_id,
                    train_seed,
                    status,
                    checkpoint_hash,
                    split_hash,
                    metrics_blob)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (
                    spec_id,
                    job["train_seed"],
                    job["status"],
                    job.get("checkpoint_hash"),
                    job.get("split_hash"),
                    Jsonb(job),
                ),  # the full job result
            )


def get_jobs(connection, experiment_id: str) -> list[dict] | None:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""SELECT j.train_seed, j.status, j.checkpoint_hash, j.split_hash, j.metrics_blob
                FROM job_results j
                JOIN specs
                 USING (spec_id)
                WHERE {EXPERIMENT_ID} = %s ORDER BY j.train_seed""",
            (experiment_id,),
        )
        jobs = [
            {
                "train_seed": seed,
                "status": status,
                "checkpoint_hash": checkpoint,
                "split_hash": split,
                **blob,
            }
            for seed, status, checkpoint, split, blob in cursor.fetchall()
        ]
    return jobs or None
