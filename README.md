# scagent

Single-cell RNA-seq analysis for the agent you already use: Claude Code, Codex, OpenCode, or any
other MCP client. scagent is an MCP server. Your agent decides what to do and explains it; scagent
runs each step as a versioned, deterministic capability and keeps a durable record of the analysis.

Every analysis lives in `scagent_sessions/` in your project folder: the events, the state, the
graph of dataset versions, and every artifact and figure. Any conversation, in any client, can
pick it up where the last one stopped.

## Install

You need [uv](https://docs.astral.sh/uv/) and, for the compute environments,
[Pixi](https://pixi.sh). scagent runs on Linux (x86-64 or ARM) and macOS 14+ on Apple silicon.

On PyPI the package is called `sc-agent`; the command it installs, and everything else, is `scagent`.

**1. Build the compute environments** (once per machine, and again after upgrading):

```bash
uvx sc-agent setup
```

This builds what the machine can run: RAPIDS single-cell, scVI and CellBender where CUDA is
available, the same steps on CPU otherwise. Each step is checked when the build finishes. The
environments take several GB in `~/.scagent/envs`; `--envs-dir` puts them elsewhere, and `--dry-run`
shows the plan first. Upgrading rebuilds only environments whose pinned packages changed.

On MSKCC's Iris, add `--site iris`: it uses the Pe'er lab's shared environments and reference
models, so nothing is built.

**2. Add scagent to your agent:**

```bash
# Claude Code
claude mcp add scagent -- uvx sc-agent mcp

# Codex
codex mcp add scagent -- uvx sc-agent mcp
```

Codex asks you to approve each scagent call. To allow them all, add
`default_tools_approval_mode = "approve"` under `[mcp_servers.scagent]` in `~/.codex/config.toml`.

OpenCode, in `opencode.json`:

```json
{
  "mcp": {
    "scagent": {
      "type": "local",
      "command": ["uvx", "sc-agent", "mcp"]
    }
  }
}
```

Desktop apps that do not read your shell's `PATH` need the full path to `uvx` (see `which uvx`).

Claude Code can also install it as a plugin, which adds a `/scagent:setup` command:

```text
/plugin install scagent --marketplace sail-mskcc/scagent
```

**3. Open your agent in a project folder and ask for an analysis.**

`uvx` keeps using the version it first installed. To upgrade, use `uvx sc-agent@latest` once; to
keep an analysis reproducible, pin a release in the command, for example `uvx sc-agent@0.2.0 mcp`.

## What your agent gets

- **Tools** for every analysis step (QC, normalization, PCA, clustering, scVI, CellBender,
  doublets, CellTypist and SCimilarity annotation, figures, notebooks), plus tools to start, list
  and reopen analyses and to switch between dataset versions.
- **Skills**: the scientific guidance for each step, served through the MCP skills extension, as
  `skill://` resources, and through a `read_skill` tool, so every client can read them.
- **Long steps as tasks.** A step still running after a few seconds becomes an MCP task for clients
  that support tasks (Claude Code does); other clients get an id to follow with `get_execution`.
- **Floors.** A few consequential steps check recorded evidence first, for example CellBender
  needs a validated raw droplet matrix, and refuse with the fix when it is missing.

## Files on your machine

| Where | What |
|---|---|
| `scagent_sessions/` in your project | every analysis: events, state, versions, artifacts, figures |
| `~/.scagent/config.toml` | which environments `scagent setup` built, and machine settings |
| `~/.scagent/.env` | optional secrets: `TAVILY_API_KEY` enables web research |
| `~/.scagent/envs/` | the compute environments (or the `--envs-dir` you chose) |

`SCAGENT_HOME` moves `~/.scagent`. `scagent serve` runs the same server over HTTP at
`http://127.0.0.1:8765/mcp`.

## Development

```bash
git clone git@github.com:sail-mskcc/scagent.git && cd scagent
uv sync --all-extras
.venv/bin/scagent setup          # on MSKCC's Iris: --site iris
.venv/bin/python -m pytest
```

Skills live in `skills/`, one folder each with `SKILL.md`, `capability.yaml`, and scripts. The core
in `src/scagent` names no skill; see `AGENTS.md` for the rules and checks.
