"""Sign and OpenTimestamps-stamp the latest committed ledger head."""

from __future__ import annotations

import os
from pathlib import Path

from src.db.connection import connect
from src.db.ledger import latest_head
from src.ledger.checkpoint import upgrade_pending_proofs, write_checkpoint


def main() -> int:
    with connect() as connection:
        head = latest_head(connection)
    if head is None:
        print("Ledger is empty; no checkpoint created.")
        return 0

    signing_key = os.environ.get("SEEDGUARD_LEDGER_SIGNING_KEY")
    if not signing_key:
        raise RuntimeError(
            "Load the Azure Key Vault signing secret into "
            "SEEDGUARD_LEDGER_SIGNING_KEY before running this script"
        )

    key_id = os.environ.get("SEEDGUARD_LEDGER_KEY_ID", "seedguard-ed25519-v1")
    checkpoint_dir = Path(
        os.environ.get("SEEDGUARD_CHECKPOINT_DIR", "ledger-checkpoints")
    )

    upgrade_pending_proofs(checkpoint_dir)
    manifest_path = write_checkpoint(head, signing_key, key_id, checkpoint_dir)
    print(f"Checkpoint created or already present: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
