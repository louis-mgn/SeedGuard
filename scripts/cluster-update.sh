#!/bin/bash

set -uo pipefail

REPO="${SEEDGUARD_REGISTRY:-ghcr.io/louis-mgn/seedguard}"
BUNDLE="${SEEDGUARD_BUNDLE:-$HOME/agent-bundle}"
IMAGES="${SEEDGUARD_IMAGES:-$HOME/images}"
ECR_HOME="${SEEDGUARD_ECR_HOME:-$HOME/ecr}"
ECR_SRC_REF="${SEEDGUARD_ECR_SRC_REF:-ghcr.io/cosminraita/ecr/src:latest}"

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

if [ -n "$ECR_SRC_REF" ]; then
    ecr_src_state="$(sync_artifact ecr-src "$ECR_SRC_REF" "$ECR_HOME")"
    echo "$ecr_src_state"
    if [ "$ecr_src_state" = "ecr-src updated" ]; then
        tar -xzf "$ECR_HOME/ecr-src.tar.gz" -C "$ECR_HOME"
    fi
fi
