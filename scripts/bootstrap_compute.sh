#!/usr/bin/env bash

set -euo pipefail

# setup
PIXI_ENVS=(
    rapids
    cellbender
    diffxpy
)

# pass --update-lock-file to re-solve pixi.lock instead of requiring it up-to-date
LOCKED_ARGS=(--locked)
for arg in "$@"; do
    if [[ "$arg" == "--update-lock-file" ]]; then
        LOCKED_ARGS=()
    fi
done

# setup pixi paths (PIXI_MANIFEST, PIXI_EXEC, PIXI_SCAGENT) from .env;
# PIXI_EXEC falls back to the pixi found by setup_gpu.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/.env" ]]; then
    source "$ROOT/.env"
fi
PIXI_EXEC="${PIXI_EXEC:-${SCAGENT_SDK_PIXI:-pixi}}"
PIXI_MANIFEST="${PIXI_MANIFEST:-$ROOT/pixi.toml}"
PIXI_SCAGENT="${PIXI_SCAGENT:-$HOME/.scagent}"

# Build from a fixed workspace so env paths survive plugin updates and checkout moves.
# shortcut: checkouts sharing one PIXI_SCAGENT share these envs; use separate roots for divergent locks.
WORKSPACE="$PIXI_SCAGENT/workspace"
mkdir -p "$WORKSPACE/scripts" "$PIXI_SCAGENT/cache"
cp "$PIXI_MANIFEST" "$WORKSPACE/pixi.toml"
cp "$(dirname "$PIXI_MANIFEST")/pixi.lock" "$WORKSPACE/pixi.lock"
cp "$ROOT/scripts/validate_compute_runtime.py" "$WORKSPACE/scripts/"

export PIXI_CACHE_NETFS_REDIRECT=never
export PIXI_CACHE_DIR=$PIXI_SCAGENT/cache
(cd "$WORKSPACE" && $PIXI_EXEC config set --local detached-environments false)

# install & test
for PIXI_ENV in "${PIXI_ENVS[@]}"; do
    $PIXI_EXEC install \
        "${LOCKED_ARGS[@]}" \
        --environment "$PIXI_ENV" \
        --manifest-path "$WORKSPACE/pixi.toml"

    $PIXI_EXEC run \
        "${LOCKED_ARGS[@]}" \
        --environment "$PIXI_ENV" \
        --manifest-path "$WORKSPACE/pixi.toml" \
        check
done

# a re-solved lock belongs to the repository, not the workspace copy
if [[ ${#LOCKED_ARGS[@]} -eq 0 ]]; then
    cp "$WORKSPACE/pixi.lock" "$(dirname "$PIXI_MANIFEST")/pixi.lock"
fi
