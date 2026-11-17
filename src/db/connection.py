"""Opens a connection to the SeedGuard PostgreSQL database (Azure Database for PostgreSQL)."""

import os

import psycopg


def connect():
    """Open a connection. The caller closes it. The password is read from SEEDGUARD_DB_PASSWORD."""
    password = os.environ.get("SEEDGUARD_DB_PASSWORD")
    if not password:
        raise RuntimeError("Set the database password first")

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
