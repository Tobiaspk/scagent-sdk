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
PIXI_SCAGENT="${PIXI_SCAGENT:?set PIXI_SCAGENT in .env to the pixi storage root (see .env.example)}"

# skip everything (installs and the ~15 s runtime checks) while the manifest,
# lock, validator, env root, and pixi version match the last passing run and
# every env still exists; a lock re-solve always takes the full path
STAMP="$ROOT/.compute-env.stamp"
ENVS_DIR="$(dirname "$PIXI_MANIFEST")/.pixi/envs"
compute_digest() {
    cat "$PIXI_MANIFEST" "$(dirname "$PIXI_MANIFEST")/pixi.lock" \
        "$ROOT/scripts/validate_compute_runtime.py" \
        <(echo "$PIXI_SCAGENT") <($PIXI_EXEC --version) | sha256sum | awk '{print $1}'
}
if [[ ${#LOCKED_ARGS[@]} -gt 0 && -f "$STAMP" && "$(<"$STAMP")" == "$(compute_digest)" ]]; then
    UP_TO_DATE=1
    for PIXI_ENV in "${PIXI_ENVS[@]}"; do
        [[ -x "$ENVS_DIR/$PIXI_ENV/bin/python" ]] || UP_TO_DATE=0
    done
    if [[ $UP_TO_DATE -eq 1 ]]; then
        exit 0
    fi
fi

mkdir -p $PIXI_SCAGENT/envs $PIXI_SCAGENT/cache

# setup pixi env
export PIXI_CACHE_NETFS_REDIRECT=never
export PIXI_CACHE_DIR=$PIXI_SCAGENT/cache
$PIXI_EXEC config set --local detached-environments $PIXI_SCAGENT/envs


# install & test
for PIXI_ENV in "${PIXI_ENVS[@]}"; do
    $PIXI_EXEC install \
        "${LOCKED_ARGS[@]}" \
        --environment "$PIXI_ENV" \
        --manifest-path "$PIXI_MANIFEST"

    $PIXI_EXEC run \
        "${LOCKED_ARGS[@]}" \
        --environment "$PIXI_ENV" \
        --manifest-path "$PIXI_MANIFEST" \
        check
done

compute_digest >"$STAMP"
