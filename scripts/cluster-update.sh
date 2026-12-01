#!/bin/bash

set -uo pipefail

REPO="${SEEDGUARD_REGISTRY:-ghcr.io/louis-mgn/seedguard}"
BUNDLE="${SEEDGUARD_BUNDLE:-$HOME/agent-bundle}"
IMAGES="${SEEDGUARD_IMAGES:-$HOME/images}"

sync_artifact() {
    local name="$1" ref="$2" dir="$3" digest="$3/.$1.digest"
    mkdir -p "$dir"
    if ! oras manifest fetch --descriptor "$ref" > "$digest.next" 2>/dev/null; then
        echo "$name unreachable"
        rm -f "$digest.next"
        return 1
    fi
    if cmp -s "$digest.next" "$digest"; then
        rm -f "$digest.next"
        echo "$name unchanged"
        return 0
    fi
    oras pull "$ref" -o "$dir" || { rm -f "$digest.next"; echo "$name pull failed"; return 1; }
    mv "$digest.next" "$digest"
    echo "$name updated"
}

bundle_state="$(sync_artifact bundle "$REPO/agent:latest" "$BUNDLE")"
echo "$bundle_state"
if [ "$bundle_state" = "bundle updated" ]; then
    tar -xzf "$BUNDLE/agent.tar.gz" -C "$BUNDLE"
fi

sync_artifact image "$REPO/ecr:latest" "$IMAGES"
