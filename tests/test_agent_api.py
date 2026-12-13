"""Tests for agent API compatibility routes."""

import pytest
from fastapi import HTTPException

from src.api.agent_api import DecisionBody, agent_post_decision


def test_deprecated_decision_endpoint_rejects_payload():
    with pytest.raises(HTTPException) as exc_info:
        agent_post_decision("experiment-id", DecisionBody(payload={}))

    assert exc_info.value.status_code == 410
    assert exc_info.value.detail == "Decision persistence is no longer supported."
