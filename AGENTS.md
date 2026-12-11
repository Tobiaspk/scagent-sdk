# AGENTS.md

Operational instructions for coding agents working in this repository.

## Environment

From the repository root, the control plane is one uv environment:

```bash
uv sync --all-extras          # .venv with scagent installed in editable mode
source .venv/bin/activate
scagent setup --site iris     # once per machine, and after a compute lock change
```

`scagent setup` builds the compute runtimes this machine needs with Pixi, each in its own folder
named after its lock entry (default `~/.scagent/envs`, choose with `--envs-dir`), and records them
in `~/.scagent/config.toml`. A runtime already built from the same lock entry is reused, not
rebuilt. On Iris, `--site iris` points at the lab's shared runtimes and reference models in
`/usersoftware/peerd/ibrahih3/`, so setup builds nothing unless a release changed a runtime's pins.

The locks are authoritative:

- `uv.lock` and `.python-version` own the Python 3.12 control plane;
- `compute/pixi.toml` and `compute/pixi.lock` own the RAPIDS, CPU, CellBender, and diffxpy runtimes;
  `compute/environments.toml` says which capability runs in which runtime.

Use uv, never bare pip, for control-plane changes. Use Pixi manifest/lock changes, never manual
pip/Conda mutation, for compute dependencies. Scientific packages execute in those runtimes, never
inside the control-plane venv.

## Checks

```bash
python -m pytest
ruff check src tests skills/*/scripts
mypy src/scagent
scagent capability validate
scagent doctor environment
```

Run the checks relevant to the change; run the complete set before finishing a scientific or
environment behavior change.

## Architecture constraints

- This project must run without `/data1/peerd/ibrahih3/cs_agent`. Its legacy package is also
  named `scagent`: never import, subclass, vendor, or shell into it. Reimplement intentional
  scientific capabilities inside focused skills using standard libraries.
- The core (`src/scagent`) names no skill or tool. Skills declare their tools, facts, floors, and
  output aliases in `capability.yaml`; a contract test enforces this.
- The scientific session is authoritative; any MCP client can continue it.
- Persist state changes as events first; `state.json` is a replayable materialized view.
- Floors are state predicates, not tool-order pipelines.
- Scientific skill code belongs with the skill; do not grow a central biology or tools
  monolith in the runtime package.
- Executable skills require matching directory, SKILL.md, and `capability.yaml` IDs. Entrypoints
  write only beneath their supplied staging directory and return the standard result envelope.
- The model's capabilities are declared to it, not discovered by it. A skill needing a host asset
  it cannot download declares a `readiness` probe; never make the model search the filesystem to
  learn what is installed or cached.
- Never let a skill edit session state or event files directly; the MCP server commits validated
  patches through the capability executor.
- Add deterministic tests for scripts/contracts and separate evals for model behavior.
- Read `docs/current-state.md` first for authoritative completed work, verified behavior, observed
  defects, and immediate priorities. Use `docs/handoff.md` for detailed historical context and
  `docs/skill-catalog.md` for the current capability taxonomy.

## Releasing

1. Set the new version in `src/scagent/__init__.py`, and bump each changed skill's version in its
   `capability.yaml`.
2. Merge to `main` with checks passing.
3. Tag and push: `git tag v0.2.1 && git push origin v0.2.1`. The release workflow checks that the
   tag matches the version, builds, smoke-tests the wheel, publishes to PyPI and creates a GitHub
   release.
4. If the release changed a compute runtime's pinned packages, run `scagent setup --site iris` once
   to build the new runtime in the shared Iris folder.

## Git

Do not commit or push unless the user asks.
