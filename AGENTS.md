# AGENTS.md

scagent is an MCP server for single-cell RNA-seq analysis. The core is `src/scagent`; each
analysis step is a skill under `skills/<id>/` (`SKILL.md`, `capability.yaml`, `scripts/`,
`references/`); `compute/` defines the scientific runtimes.

## Commands

```bash
uv sync --all-extras                      # control-plane environment, scagent installed editable
uv run python -m pytest                   # all tests; one file: uv run python -m pytest tests/unit/cli_test.py
uv run ruff check src tests skills/*/scripts
uv run mypy src/scagent
uv run scagent capability validate        # every skill's manifest, entrypoints and declarations
uv run scagent setup                      # build compute runtimes (needed for live runs and doctor)
uv run scagent doctor environment         # import-check every runtime
```

Run all of the checks before finishing a change. Tests that need pandas or AnnData skip in the
control-plane environment, because scientific packages are not installed there.

## Rules that are easy to break

- The core never names a skill or tool. Skills declare their tools, owned facts (with `node` or
  `session` scope), floors and output aliases in `capability.yaml`;
  `tests/contracts/core_names_no_skill_test.py` enforces this.
- A skill's directory name, `SKILL.md` name and `capability.yaml` id must match. Entrypoints write
  only under the staging directory they are given and return the standard result envelope; they
  never edit session state or event files.
- Bump a skill's version in `capability.yaml` whenever its behaviour, outputs or guidance change.
  Results record the version, so one version must never mean two behaviours.
- Floors are checks on recorded facts for consequential steps only. They never encode tool order
  or "ask the user first": tools take scientific inputs explicitly and report facts.
- Capabilities are declared, never discovered. A skill that needs a host asset it cannot download
  declares a `readiness` probe; never make the model search the filesystem for what is installed.
- Scientific packages run only in the Pixi runtimes under `compute/`, never in the uv environment.
  Change compute dependencies through `compute/pixi.toml` and `compute/pixi.lock`, and
  control-plane dependencies through uv; never pip or conda by hand. Keep decision logic in skill
  scripts pure Python or NumPy so it stays testable without pandas.
- Session state is event-sourced: events first, `state.json` is a replayable view. Artifacts are
  immutable and never overwritten. Inline tool results stay under 48 KiB.
- `adata.uns["scagent_sdk"]` is the provenance key inside every AnnData file scagent writes. It is
  a data contract: keep the name.
- An older, unrelated project also ships a package named `scagent`. Never import, vendor or depend
  on it.
- Nothing in the repository is specific to one cluster or person. Shared paths and model locations
  belong in a site file that a group keeps on its own machines (`scagent setup --site FILE`).
- Tests, live compute, model behaviour and biological correctness are separate kinds of evidence.
  A passing test suite does not show that an analysis is scientifically right.

## Commits and pull requests

- Do not commit or push unless asked.
- Write plain, readable commit messages and pull request descriptions: what changed and why.
  No AI attribution or co-author trailers, and no internal shorthand.

## Releasing

1. Set the version in `src/scagent/__init__.py` (the PyPI package is `sc-agent`) and bump each
   changed skill's version.
2. Merge to `main` with checks passing.
3. Push a matching tag, for example `git tag -a v0.3.1 -m "scagent 0.3.1" && git push origin v0.3.1`.
   The release workflow checks the tag against the version, builds, validates the built package,
   publishes to PyPI and creates a GitHub release.
4. If the release changes a runtime's pinned packages, rebuild that runtime anywhere a shared
   setup is kept: `scagent setup --site FILE`.
