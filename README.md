# scagent

Skill-driven single-cell RNA-seq analysis, served as an MCP server so you can use it from the agent
you already have: Claude Code, Codex, OpenCode, or any other MCP client.

Every analysis step is a versioned capability with deterministic code. Each analysis keeps its own
record in `scagent_sessions/` in your project folder: the events, the state, the version graph, and
every artifact and figure, so work can be traced and continued from any conversation.

## Setup

```bash
git clone git@github.com:hussenmi/scagent-sdk.git
cd scagent-sdk
uv sync
.venv/bin/scagent setup
```

`scagent setup` builds the compute environments this machine needs with [Pixi](https://pixi.sh)
(RAPIDS where CUDA is available) in `~/.scagent/envs`, checks each one, and records them in
`~/.scagent/config.toml`. They take several GB; `--envs-dir` puts them elsewhere. Run it again
after upgrading: environments whose lock entry did not change are reused.

## Add it to your agent

Use the full path to `scagent` in this checkout's `.venv`:

```bash
# Claude Code
claude mcp add scagent -- /path/to/scagent-sdk/.venv/bin/scagent mcp

# Codex
codex mcp add scagent -- /path/to/scagent-sdk/.venv/bin/scagent mcp
```

OpenCode (`opencode.json`):

```json
{ "mcp": { "scagent": { "type": "local", "command": ["/path/to/scagent-sdk/.venv/bin/scagent", "mcp"] } } }
```

Then open your agent in a project folder and ask for an analysis. `scagent serve` runs the same
server over HTTP at `http://127.0.0.1:8765/mcp` instead.

Skills are served through the MCP skills extension, as `skill://` resources, and through the
`read_skill` tool, so every client can read them. A slow step (scVI, CellBender) comes back as an
MCP task to clients that support tasks, such as Claude Code; other clients get an execution id to
follow with `get_execution`. `SCAGENT_TASK_WAIT_SECONDS` (default 5) and
`SCAGENT_INLINE_WAIT_SECONDS` (default 45) set how long a call is waited on first.

Optional: put `TAVILY_API_KEY` in `~/.scagent/.env` (see `.env.example`) to enable web research.
