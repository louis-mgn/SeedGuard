"""Opens a connection to the SeedGuard PostgreSQL database (Azure Database for PostgreSQL)."""

import os
import psycopg
from pathlib import Path
from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def connect():
    """Open a connection. The caller closes it. The password comes from the .env file."""
    load_dotenv(ENV_FILE)
    password = os.environ.get("SEEDGUARD_DB_PASSWORD")
    if not password:
        raise RuntimeError("Set the db password in .env file")

    return psycopg.connect(
        user=os.environ.get("SEEDGUARD_DB_USER", "seedguardadmin"),
        password=password,
        host=os.environ.get(
            "SEEDGUARD_DB_HOST", "seedguard.postgres.database.azure.com"
        ),
        port=int(os.environ.get("SEEDGUARD_DB_PORT", "5432")),
        dbname=os.environ.get("SEEDGUARD_DB_NAME", "postgres"),
        sslmode="require",
        connect_timeout=10,
    )
