#!/bin/bash

set -uo pipefail

INTERVAL="${SEEDGUARD_WATCH_SECONDS:-600}"
LAUNCHER="${SEEDGUARD_LAUNCHER:-$HOME/run_agent.sh}"
UPDATE="${SEEDGUARD_UPDATE:-$HOME/agent-bundle/scripts/cluster-update.sh}"

running() { pgrep -u "$USER" -f "agent\.slurm_agent" > /dev/null; }
jobs_queued() { squeue -h -u "$USER" -o "%j" 2>/dev/null | grep -q "^sg-"; }

while true; do
    echo "--- $(date -Is)"
    if bash "$UPDATE" 2>/dev/null | grep "bundle updated" > /dev/null; then
        if jobs_queued; then
            echo "new bundle held back: jobs in flight"
        else
            echo "new bundle: restarting agent"
            pkill -u "$USER" -f "agent\.slurm_agent"
            sleep 5
        fi
    fi
    if ! running; then
        echo "starting agent"
        setsid nohup bash "$LAUNCHER" >> "$HOME/agent.log" 2>&1 &
    fi
    sleep "$INTERVAL"
done
