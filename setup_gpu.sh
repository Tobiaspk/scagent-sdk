#!/usr/bin/env bash

# Source this file from the project root: source setup_gpu.sh
# The shell hosts only the lightweight agent runtime. Scientific GPU work is
# dispatched to explicit physical runtimes by the environment broker.
_SCAGENT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_SCAGENT_UV="$(command -v uv 2>/dev/null || true)"

if [[ -z "${_SCAGENT_UV}" ]]; then
  for _SCAGENT_UV_CANDIDATE in \
    "${HOME}/.local/bin/uv" \
    "/data1/peerd/${USER}/tools/miniconda3/bin/uv" \
    "/usersoftware/peerd/${USER}/bin/uv"; do
    if [[ -x "${_SCAGENT_UV_CANDIDATE}" ]]; then
      _SCAGENT_UV="${_SCAGENT_UV_CANDIDATE}"
      break
    fi
  done
fi

if [[ -z "${_SCAGENT_UV}" || ! -x "${_SCAGENT_UV}" ]]; then
  echo "scagent setup requires uv (install it or add it to PATH)" >&2
  return 1 2>/dev/null || exit 1
fi

_SCAGENT_PIXI="${SCAGENT_PIXI:-$(command -v pixi 2>/dev/null || true)}"
if [[ -z "${_SCAGENT_PIXI}" ]]; then
  for _SCAGENT_PIXI_CANDIDATE in \
    "${HOME}/.pixi/bin/pixi" \
    "/usersoftware/peerd/${USER}/.pixi/bin/pixi"; do
    if [[ -x "${_SCAGENT_PIXI_CANDIDATE}" ]]; then
      _SCAGENT_PIXI="${_SCAGENT_PIXI_CANDIDATE}"
      break
    fi
  done
fi

if [[ -z "${_SCAGENT_PIXI}" || ! -x "${_SCAGENT_PIXI}" ]]; then
  echo "scagent setup requires Pixi" >&2
  return 1 2>/dev/null || exit 1
fi

# Remove an already-active Python venv before activating this project's venv.
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  deactivate 2>/dev/null || true
  PATH="$(printf '%s' "${PATH}" | tr ':' '\n' | grep -vxF "${VIRTUAL_ENV}/bin" | paste -sd ':' -)"
  export PATH
  unset VIRTUAL_ENV
fi

# Conda base is often auto-activated on Iris. It is not the agent runtime and
# must not leak CONDA_PREFIX/PATH state into broker workers.
if declare -F conda >/dev/null 2>&1; then
  while [[ "${CONDA_SHLVL:-0}" -gt 0 ]]; do
    conda deactivate >/dev/null 2>&1 || break
  done
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
  PATH="$(printf '%s' "${PATH}" | tr ':' '\n' | grep -vxF "${CONDA_PREFIX}/bin" | paste -sd ':' -)"
  export PATH
  unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL
fi

SCAGENT_UV="${_SCAGENT_UV}" \
  "${_SCAGENT_ROOT}/scripts/bootstrap_agent.sh" || {
    return 1 2>/dev/null || exit 1
  }

SCAGENT_PIXI="${_SCAGENT_PIXI}" \
  "${_SCAGENT_ROOT}/scripts/bootstrap_compute.sh" || {
  return 1 2>/dev/null || exit 1
}

source "${_SCAGENT_ROOT}/.venv/bin/activate"

export SCAGENT_PROJECT_ROOT="${_SCAGENT_ROOT}"
export SCAGENT_UV="${_SCAGENT_UV}"
export SCAGENT_PIXI="${_SCAGENT_PIXI}"
export SCAGENT_SKILLS_DIR="${SCAGENT_SKILLS_DIR:-${_SCAGENT_ROOT}/skills}"
export SCAGENT_ENVIRONMENTS_FILE="${SCAGENT_ENVIRONMENTS_FILE:-${_SCAGENT_ROOT}/configs/environments/iris.toml}"
export SCAGENT_ENV_FILE="${SCAGENT_ENV_FILE:-${_SCAGENT_ROOT}/.env}"

echo "scagent environment ready"
echo "  agent:    ${VIRTUAL_ENV}/bin/python"
echo "  sessions: ./scagent_sessions in the folder the MCP client starts in"
echo "  compute:  brokered from ${SCAGENT_ENVIRONMENTS_FILE}"
echo "  locks:    uv.lock + pixi.lock"
echo "Add to Claude Code: claude mcp add scagent -- ${VIRTUAL_ENV}/bin/scagent mcp"

unset _SCAGENT_ROOT _SCAGENT_UV _SCAGENT_UV_CANDIDATE
unset _SCAGENT_PIXI _SCAGENT_PIXI_CANDIDATE
