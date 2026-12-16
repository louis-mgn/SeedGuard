"""Generate a private Ed25519 key for the ledger signing secret."""

from __future__ import annotations

import base64

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def main() -> None:
    private_key = Ed25519PrivateKey.generate()
    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    print("Store this value in Azure Key Vault as a secret:")
    print(base64.b64encode(private_bytes).decode("ascii"))
    print("\nPublic key (safe to publish):")
    print(public_pem.decode("ascii"), end="")


if __name__ == "__main__":
    main()
