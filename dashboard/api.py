import os
import requests

API_URL = os.environ.get("SEEDGUARD_API_URL", "http://127.0.0.1:8000")


def queue_experiment(config: dict, agent_id: str | None = None) -> str:
    path = "/experiments" + (f"?agent_id={agent_id}" if agent_id else "")
    response = send_request("POST", path, body=config)
    return response["experiment_id"]


def list_adapters() -> list[str]:
    response = send_request("GET", "/adapters")
    return response["adapters"]


def get_adapter(name: str) -> dict:
    return send_request("GET", "/adapters/" + name)


def list_checkpoints(adapter: str, agent_id: str | None = None) -> list[str]:
    path = "/adapters/" + adapter + "/checkpoints"
    response = send_request("GET", path + (f"?agent_id={agent_id}" if agent_id else ""))
    return response["checkpoints"]


def list_agents() -> list[dict]:
    response = send_request("GET", "/agents")
    return response["agents"]


def list_experiments() -> list[dict]:
    response = send_request("GET", "/experiments")
    return response["experiments"]


def get_experiment(experiment_id: str) -> dict:
    return send_request("GET", "/experiments/" + experiment_id)


def cancel_experiment(experiment_id: str) -> dict:
    return send_request("POST", "/experiments/" + experiment_id + "/cancel")


def send_request(method: str, path: str, body: dict | None = None) -> dict:
    try:
        response = requests.request(method, API_URL + path, json=body, timeout=60)
    except requests.ConnectionError, requests.Timeout:
        raise RuntimeError("The API call failed")

    if not response.ok:
        if "json" in response.headers.get("content-type", ""):
            raise RuntimeError(response.json().get("detail"))
        raise RuntimeError(response.text)

    return response.json()
