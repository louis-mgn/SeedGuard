"""FastAPI application for running SeedGuard experiments.

Run with ``uvicorn src.api.main:app --reload`` or ``python -m src.api.main``.

The routes live in two files:

- ``dashboard_api.py`` (DashboardAPI): what the dashboard calls (no token)
- ``agent_api.py`` (AgentAPI): what the cluster agent calls (Bearer ``SEEDGUARD_AGENT_TOKEN``)

Training never runs here; the login-node agent does that.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api import agent_api, dashboard_api

# Load once at import so local uvicorn picks up .env without shell export.
_ = load_dotenv(Path(__file__).resolve().parents[2] / ".env")

app = FastAPI(title="SeedGuard API", version="1.0.0")
app.include_router(dashboard_api.router)
app.include_router(agent_api.router)


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    problems = [
        f"- `{'.'.join(str(part) for part in problem['loc'][1:]) or 'config'}`: {problem['msg']}"
        for problem in error.errors()
    ]
    return JSONResponse(
        status_code=422, content={"detail": "Invalid request:\n" + "\n".join(problems)}
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
