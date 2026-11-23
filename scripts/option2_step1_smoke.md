# Step 1 smoke — SQL + API + fake agent token

Existing sync `POST /experiment/run` is untouched. This checks the **new** Option 2 queue.

## Prerequisites

1. `scripts/build.sql` already applied (specs / job_results).
2. Apply additive schema:

```bash
psql "$DATABASE_URL" -f scripts/option2_schema.sql
```

3. In `.env`:

```env
SEEDGUARD_DB_PASSWORD=...
SEEDGUARD_AGENT_TOKEN=dev-agent-token-change-me
```

4. Start API:

```bash
poetry run uvicorn src.api.main:app --reload --port 8000
```

## curl (Git Bash / WSL / macOS / Linux)

```bash
export API=http://127.0.0.1:8000
export TOKEN=dev-agent-token-change-me

# Create (202) — does NOT train
curl -sS -X POST "$API/experiments" \
  -H "Content-Type: application/json" \
  -d "{\"config\": $(python -c "import json,pathlib; print(json.dumps(pathlib.Path('tests/dummy_linear.yaml').read_text()))"), \"stopping\": {\"metric\": \"mse\", \"min_seeds\": 2, \"max_seeds\": 3, \"batch_size\": 2}}"
# -> {"experiment_id":"...","status":"queued"}

export EXP=<paste experiment_id>

# Lease (agent)
curl -sS -D - -X POST "$API/agent/experiments/lease" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"agent_id":"test-agent","adapters":["dummy"]}'

# No auth -> 401
curl -sS -o /dev/null -w "%{http_code}\n" -X POST "$API/agent/experiments/lease" \
  -H "Content-Type: application/json" \
  -d '{"agent_id":"test-agent"}'

# Post a fake seed result
curl -sS -X POST "$API/agent/experiments/$EXP/jobs" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"train_seed":1,"attempt":1,"result":{"train_seed":1,"status":"completed","metrics":{"0":{"mse":0.1}}}}'

# Decision + complete
curl -sS -X POST "$API/agent/experiments/$EXP/decisions" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"payload":{"action":"stop","reason":"smoke"}}'

curl -sS -X POST "$API/agent/experiments/$EXP/complete" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"status":"completed","stop_info":{"reason":"smoke"}}'

# Empty queue -> 204
curl -sS -o /dev/null -w "%{http_code}\n" -X POST "$API/agent/experiments/lease" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"agent_id":"test-agent","adapters":["dummy"]}'
```

## PowerShell

```powershell
$API = "http://127.0.0.1:8000"
$TOKEN = "dev-agent-token-change-me"
$yaml = Get-Content -Raw tests/dummy_linear.yaml
$body = @{ config = $yaml; stopping = @{ metric = "mse"; min_seeds = 2; max_seeds = 3; batch_size = 2 } } | ConvertTo-Json -Depth 5
$created = Invoke-RestMethod -Method Post -Uri "$API/experiments" -ContentType "application/json" -Body $body
$created
$EXP = $created.experiment_id
$headers = @{ Authorization = "Bearer $TOKEN" }
Invoke-RestMethod -Method Post -Uri "$API/agent/experiments/lease" -Headers $headers -ContentType "application/json" -Body (@{ agent_id = "test-agent"; adapters = @("dummy") } | ConvertTo-Json)
```

## Pass criteria

| Check | Expected |
|-------|----------|
| `POST /experiments` | 202 + `queued` |
| Lease with token | 200 + spec payload |
| Lease without token | 401 |
| Second lease when empty | 204 |
| Post job / decision / complete | 200 |
| Old `POST /experiment/run` | Still works as before |
