"""Create signed OpenTimestamps checkpoints for the ledger chain head."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

logger = logging.getLogger(__name__)
_KEY_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]+")


def build_signed_checkpoint(
    head: dict[str, Any],
    signing_key: str,
    key_id: str,
) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    """Build canonical checkpoint bytes, signature, and public-key PEM."""
    if not _KEY_ID_PATTERN.fullmatch(key_id):
        raise ValueError("key_id may contain only letters, digits, '.', '_' and '-'")
    if (
        not isinstance(head.get("sequence_id"), int)
        or head["sequence_id"] < 1
        or not isinstance(head.get("current_hash"), str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", head["current_hash"])
        or not isinstance(head.get("timestamp"), str)
    ):
        raise ValueError("ledger head is not a valid checkpoint input")

    try:
        private_bytes = base64.b64decode(signing_key, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("SEEDGUARD_LEDGER_SIGNING_KEY must be valid base64") from error
    if len(private_bytes) != 32:
        raise ValueError("Ed25519 private key must decode to exactly 32 bytes")

    private_key = Ed25519PrivateKey.from_private_bytes(private_bytes)
    public_key = private_key.public_key()
    public_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    public_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    checkpoint = {
        "schema_version": 1,
        "ledger_id": "seedguard",
        "sequence_id": head["sequence_id"],
        "current_hash": head["current_hash"],
        "ledger_timestamp": head["timestamp"],
        "signing": {
            "algorithm": "Ed25519",
            "key_id": key_id,
            "public_key_sha256": "sha256:" + hashlib.sha256(public_bytes).hexdigest(),
        },
    }
    checkpoint_bytes = json.dumps(
        checkpoint,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    signature = private_key.sign(checkpoint_bytes)
    return checkpoint, checkpoint_bytes, signature, public_pem


def upgrade_pending_proofs(checkpoint_dir: Path) -> None:
    """Ask OpenTimestamps calendars to upgrade previously created proofs."""
    for proof_path in sorted(checkpoint_dir.glob("*.json.ots")):
        with TemporaryDirectory(prefix="seedguard-ots-") as temporary_directory:
            temporary_proof = Path(temporary_directory) / proof_path.name
            temporary_proof.write_bytes(proof_path.read_bytes())
            result = subprocess.run(
                ["ots", "upgrade", str(temporary_proof)],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode:
                logger.warning(
                    "OpenTimestamps proof upgrade is still pending for %s: %s",
                    proof_path.name,
                    result.stderr.strip() or result.stdout.strip(),
                )
            elif temporary_proof.exists():
                proof_path.write_bytes(temporary_proof.read_bytes())
            else:
                logger.warning(
                    "OpenTimestamps did not produce an upgraded proof for %s.",
                    proof_path.name,
                )


def write_checkpoint(
    head: dict[str, Any],
    signing_key: str,
    key_id: str,
    checkpoint_dir: Path,
) -> Path:
    """Write the signed manifest and its OpenTimestamps proof."""
    checkpoint, checkpoint_bytes, signature, public_pem = build_signed_checkpoint(
        head, signing_key, key_id
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    public_key_dir = checkpoint_dir / "keys"
    public_key_dir.mkdir(parents=True, exist_ok=True)

    public_key_path = public_key_dir / f"{key_id}.pem"
    if public_key_path.exists():
        if public_key_path.read_bytes() != public_pem:
            raise RuntimeError(
                f"key id {key_id!r} already exists with a different public key"
            )
    else:
        public_key_path.write_bytes(public_pem)

    sequence_id = checkpoint["sequence_id"]
    hash_suffix = checkpoint["current_hash"].removeprefix("sha256:")[:16]
    manifest_path = checkpoint_dir / f"{sequence_id:020d}-{hash_suffix}.json"
    signature_path = manifest_path.with_suffix(".sig")
    proof_path = Path(f"{manifest_path}.ots")

    if manifest_path.exists() and manifest_path.read_bytes() != checkpoint_bytes:
        raise RuntimeError(
            f"ledger sequence {sequence_id} already has a different checkpoint"
        )
    manifest_path.write_bytes(checkpoint_bytes)

    signature_text = base64.b64encode(signature) + b"\n"
    if signature_path.exists() and signature_path.read_bytes() != signature_text:
        raise RuntimeError(
            f"ledger sequence {sequence_id} already has a different signature"
        )
    signature_path.write_bytes(signature_text)

    if not proof_path.exists():
        _ = subprocess.run(["ots", "stamp", str(manifest_path)], check=True)
    if not proof_path.exists():
        raise RuntimeError(f"OpenTimestamps did not create {proof_path.name}")

    return manifest_path
