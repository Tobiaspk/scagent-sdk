@AGENTS.md

## Claude Code

- To try the server in Claude Code without touching your own configuration, use a throwaway MCP
  config and restrict tools to scagent:
  `claude -p "..." --mcp-config /tmp/scagent-mcp.json --strict-mcp-config --allowedTools "mcp__scagent__*"`,
  where the JSON is `{"mcpServers": {"scagent": {"command": "<repo>/.venv/bin/scagent", "args": ["mcp"]}}}`.
  `claude -p` declares no MCP extensions, so it exercises the plain fallbacks (`read_skill`,
  `get_execution`); an interactive session uses MCP tasks for slow steps.
- After editing `plugins/` or `.claude-plugin/`, run `claude plugin validate .`.
- Personal notes for this checkout (local paths, data, private docs) go in `CLAUDE.local.md`,
  which git ignores.
