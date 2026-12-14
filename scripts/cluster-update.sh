#!/bin/bash

set -uo pipefail

REPO="${SEEDGUARD_REGISTRY:-ghcr.io/louis-mgn/seedguard}"
BUNDLE="${SEEDGUARD_BUNDLE:-$HOME/agent-bundle}"
IMAGES="${SEEDGUARD_IMAGES:-$HOME/images}"
ECR_HOME="${SEEDGUARD_ECR_HOME:-$HOME/ecr}"
ECR_SRC_REF="${SEEDGUARD_ECR_SRC_REF-ghcr.io/cosminraita/ecr/src:latest}"
REGISTRY_AUTH="${SEEDGUARD_REGISTRY_AUTH:-$HOME/.docker/config.json}"
RETRIES="${SEEDGUARD_PULL_RETRIES:-30}"

if [ -t 2 ]; then
    PROGRESS=(-S)
else
    PROGRESS=(-sS)
fi

registry_token() {
    local host="$1" repo="$2" basic
    local auth=()
    basic="$(python3 -c '
import json, sys
print(json.load(open(sys.argv[1]))["auths"][sys.argv[2]]["auth"])
' "$REGISTRY_AUTH" "$host" 2>/dev/null)" &&
        auth=(-H "Authorization: Basic $basic")
    curl -fsS "${auth[@]}" "https://$host/token?scope=repository:$repo:pull" |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])'
}

verified() {
    echo "${1#sha256:}  $2" | sha256sum -c --status - 2>/dev/null
}

fetch_blob() {
    local host="$1" repo="$2" digest="$3" out="$4" token attempt have
    local label
    label="$(basename "$out")"
    for ((attempt = 1; attempt <= RETRIES; attempt++)); do
        if [ -s "$out" ] && verified "$digest" "$out"; then
            return 0
        fi
        if ! token="$(registry_token "$host" "$repo")"; then
            echo "$label: no pull token ($attempt/$RETRIES)" >&2
            sleep 10
            continue
        fi
        have=0
        [ -f "$out" ] && have="$(stat -c%s "$out")"
        if curl -fL -C "$have" --connect-timeout 30 \
            --speed-limit 1024 --speed-time 60 "${PROGRESS[@]}" \
            -H "Authorization: Bearer $token" \
            "https://$host/v2/$repo/blobs/$digest" |
            dd of="$out" bs=16M iflag=fullblock oflag=append \
                conv=notrunc status=none; then
            verified "$digest" "$out" && return 0
            echo "$label: checksum mismatch, starting over" >&2
            rm -f "$out"
        else
            echo "$label: transfer dropped ($attempt/$RETRIES), resuming" >&2
            sleep 5
        fi
    done
    return 1
}

sync_artifact() {
    local name="$1" ref="$2" dir="$3" digest="$3/.$1.digest"
    local host="${ref%%/*}" path="${ref#*/}"
    local repo="${path%:*}" manifest layers layer_digest title part
    mkdir -p "$dir"
    if ! oras manifest fetch --descriptor "$ref" \
        > "$digest.next" 2>/dev/null ||
        ! manifest="$(oras manifest fetch "$ref" 2>/dev/null)"; then
        echo "$name unreachable"
        rm -f "$digest.next"
        return 1
    fi
    if cmp -s "$digest.next" "$digest"; then
        rm -f "$digest.next"
        echo "$name unchanged"
        return 0
    fi

    layers="$(python3 -c '
import json, sys
key = "org.opencontainers.image.title"
layers = json.load(sys.stdin).get("layers", [])
titled = [x for x in layers if key in x.get("annotations", {})]
print("\n".join(x["digest"] + "\t" + x["annotations"][key] for x in titled))
' <<< "$manifest")"
    if [ -z "$layers" ]; then
        rm -f "$digest.next"
        echo "$name pull empty"
        return 1
    fi

    while IFS=$'\t' read -r layer_digest title; do
        part="$dir/.$title.${layer_digest#sha256:}.part"
        if [ -f "$dir/$title" ] && verified "$layer_digest" "$dir/$title"; then
            continue
        fi
        if ! fetch_blob "$host" "$repo" "$layer_digest" "$part"; then
            rm -f "$digest.next"
            echo "$name pull failed"
            return 1
        fi
    done <<< "$layers"

    while IFS=$'\t' read -r layer_digest title; do
        part="$dir/.$title.${layer_digest#sha256:}.part"
        if [ -f "$part" ]; then
            mv -f "$part" "$dir/$title"
        fi
        find "$dir" -maxdepth 1 -name ".$title.*.part" -delete
    done <<< "$layers"
    mv "$digest.next" "$digest"
    echo "$name updated"
}

bundle_state="$(sync_artifact bundle "$REPO/agent:latest" "$BUNDLE")"
echo "$bundle_state"
if [ "$bundle_state" = "bundle updated" ]; then
    tar -xzf "$BUNDLE/agent.tar.gz" -C "$BUNDLE"
fi

sync_artifact ecr "$REPO/ecr:latest" "$IMAGES"
sync_artifact dummy "$REPO/dummy:latest" "$IMAGES"
sync_artifact distilbert "$REPO/distilbert:latest" "$IMAGES"

if [ -n "$ECR_SRC_REF" ]; then
    ecr_src_state="$(sync_artifact ecr-src "$ECR_SRC_REF" "$ECR_HOME")"
    echo "$ecr_src_state"
    if [ "$ecr_src_state" = "ecr-src updated" ]; then
        tar -xzf "$ECR_HOME/ecr-src.tar.gz" -C "$ECR_HOME"
    fi
fi
