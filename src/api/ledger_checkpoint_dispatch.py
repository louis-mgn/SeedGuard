"""Trigger the repository workflow that signs and timestamps a ledger head."""

from __future__ import annotations

import json
import logging
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


def dispatch_ledger_checkpoint() -> None:
    """Request a checkpoint after the caller has committed its transaction."""
    token = os.environ.get("SEEDGUARD_CHECKPOINT_GITHUB_TOKEN")
    if not token:
        logger.error(
            "Ledger checkpoint was not dispatched: "
            "SEEDGUARD_CHECKPOINT_GITHUB_TOKEN is not configured."
        )
        return

    repository = os.environ.get(
        "SEEDGUARD_CHECKPOINT_REPOSITORY", "louis-mgn/SeedGuard"
    )
    if repository.count("/") != 1 or any(not part for part in repository.split("/")):
        logger.error("Ledger checkpoint repository must be in owner/repo format.")
        return

    owner, repo = repository.split("/")
    workflow = "ledger-checkpoint.yml"
    url = (
        f"https://api.github.com/repos/{owner}/{repo}/actions/workflows/"
        f"{workflow}/dispatches"
    )
    request = Request(
        url,
        data=json.dumps(
            {"ref": os.environ.get("SEEDGUARD_CHECKPOINT_REF", "main")}
        ).encode("utf-8"),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "SeedGuard-ledger-checkpoint",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            if response.status != 204:
                logger.error(
                    "GitHub checkpoint dispatch returned unexpected HTTP %s.",
                    response.status,
                )
    except HTTPError as error:
        logger.error("GitHub checkpoint dispatch failed with HTTP %s.", error.code)
    except URLError as error:
        logger.error("GitHub checkpoint dispatch failed: %s", error.reason)
