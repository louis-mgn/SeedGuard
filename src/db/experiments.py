import hashlib
import json

from psycopg.types.json import Jsonb

# The experiment id, e.g. dummy-linear-3fa9c1d2 (adapter, backbone, start of the config hash)
EXPERIMENT_ID = "adapter_name || '-' || backbone_name || '-' || left(config_hash, 8)"


def save_experiment(connection, config: dict) -> tuple[str, str]:
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    with connection.cursor() as cursor:
        cursor.execute(
            f"""INSERT INTO specs (adapter_name, backbone_name, raw_config, config_hash)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (config_hash)
                 DO UPDATE SET adapter_name = EXCLUDED.adapter_name
                RETURNING spec_id, {EXPERIMENT_ID}""",
            (config["adapter"], config["backbone"], Jsonb(config), config_hash),
        )
        return cursor.fetchone()


def list_experiments(connection) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT {EXPERIMENT_ID} FROM specs ORDER BY created_at")
        return [row[0] for row in cursor.fetchall()]
