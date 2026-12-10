"""scagent as one MCP server, usable from any MCP client.

Every capability declared by a skill becomes a tool. A call goes straight to the capability
executor, which checks the tool's declared floors, runs it in its environment, stages the result,
and is then committed here. Nothing depends on a particular client: there are no client hooks, so
the same guarantees hold in Claude Code, Codex, OpenCode, or anything else that speaks MCP.
"""

from __future__ import annotations

import asyncio
import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import mcp.types as types
from mcp.server.lowlevel import Server

from scagent_sdk.capabilities.manifest import CapabilityTool
from scagent_sdk.capabilities.readiness import render_readiness_block
from scagent_sdk.capabilities.registry import CapabilityRegistry, SkillPackage
from scagent_sdk.errors import ScagentSDKError
from scagent_sdk.server.analyses import AnalysisCatalog, NoOpenAnalysis

SERVER_NAME = "scagent"

_NO_ARGUMENTS: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}

# Tools that manage analyses and guidance rather than doing science. Their names must not collide
# with a capability's; build_server refuses a skill that declares one of them.
ANALYSIS_TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="start_analysis",
        description=(
            "Start a new analysis in this project and make it the open one. Use for a new "
            "dataset or a deliberately fresh start; to continue earlier work use open_analysis."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short human-readable title."}
            },
            "required": ["title"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="list_analyses",
        description="List the analyses in this project, most recent first, and which is open.",
        inputSchema=_NO_ARGUMENTS,
    ),
    types.Tool(
        name="open_analysis",
        description=(
            "Open an existing analysis so later tool calls continue it. This switches between "
            "analyses; to switch dataset versions inside one analysis use switch_analysis_version."
        ),
        inputSchema={
            "type": "object",
            "properties": {"analysis_id": {"type": "string"}},
            "required": ["analysis_id"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="get_analysis_state",
        description=(
            "Recorded state of the open analysis: dataset, facts, decisions, artifact index, and "
            "authoritative file paths. Call it at the start of a conversation that continues "
            "earlier work instead of repeating completed steps."
        ),
        inputSchema=_NO_ARGUMENTS,
    ),
    types.Tool(
        name="read_skill",
        description=(
            "Read a skill's scientific guidance (SKILL.md by default) or one of its reference "
            "files. Read the relevant skill before choosing a method or interpreting a result."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "skill": {"type": "string", "description": "Skill name, e.g. single-cell-qc."},
                "path": {
                    "type": "string",
                    "description": "File inside the skill, e.g. references/thresholds.md.",
                    "default": "SKILL.md",
                },
            },
            "required": ["skill"],
            "additionalProperties": False,
        },
    ),
)


def base_instructions() -> str:
    return (files("scagent_sdk.server") / "instructions.md").read_text(encoding="utf-8")


def render_instructions(registry: CapabilityRegistry, catalog: AnalysisCatalog) -> str:
    skills = "\n".join(f"- {skill.name}" for skill in registry.skills())
    parts = [
        base_instructions().strip(),
        "## Skills\n\nRead one with `read_skill`:\n\n" + skills,
        render_readiness_block(catalog.readiness, catalog.environments),
    ]
    return "\n\n".join(part for part in parts if part)


def _text(value: str, *, error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=value)], isError=error)


def _json(value: Any) -> types.CallToolResult:
    return _text(json.dumps(value, indent=2, sort_keys=True, default=str))


def _content(items: list[dict[str, Any]]) -> list[types.ContentBlock]:
    blocks: list[types.ContentBlock] = []
    for item in items:
        if item.get("type") == "image":
            blocks.append(
                types.ImageContent(
                    type="image", data=str(item["data"]), mimeType=str(item["mimeType"])
                )
            )
        else:
            blocks.append(types.TextContent(type="text", text=str(item.get("text", ""))))
    return blocks


def _read_skill_file(registry: CapabilityRegistry, skill: str, relative: str) -> str:
    known = {item.name: item.root for item in registry.skills()}
    root = known.get(skill)
    if root is None:
        raise ScagentSDKError(f"unknown skill {skill!r}; known skills: {', '.join(sorted(known))}")
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        files_here = sorted(
            str(path.relative_to(root))
            for path in root.rglob("*")
            if path.is_file() and path.suffix == ".md"
        )
        raise ScagentSDKError(
            f"{relative!r} is not a file in skill {skill!r}; "
            f"readable files: {', '.join(files_here)}"
        )
    return target.read_text(encoding="utf-8")


def build_server(
    registry: CapabilityRegistry,
    catalog: AnalysisCatalog,
    *,
    packages: tuple[SkillPackage, ...] | None = None,
) -> Server[Any, Any]:
    packages = registry.discover() if packages is None else packages
    reserved = {tool.name for tool in ANALYSIS_TOOLS}
    capabilities: dict[str, tuple[SkillPackage, CapabilityTool]] = {}
    for package in packages:
        for spec in package.manifest.tools:
            if spec.name in reserved or spec.name in capabilities:
                raise ScagentSDKError(
                    f"tool name {spec.name!r} in skill {package.manifest.skill_id!r} is already "
                    "used by another tool"
                )
            capabilities[spec.name] = (package, spec)

    server: Server[Any, Any] = Server(
        SERVER_NAME, instructions=render_instructions(registry, catalog)
    )

    tool_table = list(ANALYSIS_TOOLS) + [
        types.Tool(name=spec.name, description=spec.description, inputSchema=spec.input_schema)
        for _package, spec in capabilities.values()
    ]

    @server.list_tools()  # type: ignore[no-untyped-call, untyped-decorator]
    async def list_tools() -> list[types.Tool]:
        return tool_table

    @server.call_tool()  # type: ignore[untyped-decorator]
    async def call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        try:
            if name in capabilities:
                package, spec = capabilities[name]
                return await _run_capability(server, catalog, package, spec, arguments)
            return _analysis_tool(name, arguments, registry, catalog)
        except NoOpenAnalysis as exc:
            return _text(str(exc), error=True)
        except ScagentSDKError as exc:
            return _text(f"{name} failed: {exc}", error=True)

    return server


def _analysis_tool(
    name: str,
    arguments: dict[str, Any],
    registry: CapabilityRegistry,
    catalog: AnalysisCatalog,
) -> types.CallToolResult:
    if name == "start_analysis":
        session = catalog.start(str(arguments["title"]))
        return _json(
            {"analysis_id": session.session_id, "directory": str(session.directory), "open": True}
        )
    if name == "list_analyses":
        return _json({"sessions_root": str(catalog.sessions_root), "analyses": catalog.list()})
    if name == "open_analysis":
        session = catalog.open(str(arguments["analysis_id"]))
        return _text(session.handoff())
    if name == "get_analysis_state":
        session, _executor = catalog.current()
        return _text(session.handoff())
    if name == "read_skill":
        relative = str(arguments.get("path") or "SKILL.md")
        return _text(_read_skill_file(registry, str(arguments["skill"]), relative))
    raise ScagentSDKError(f"unknown tool {name!r}")


async def _run_capability(
    server: Server[Any, Any],
    catalog: AnalysisCatalog,
    package: SkillPackage,
    spec: CapabilityTool,
    arguments: dict[str, Any],
) -> types.CallToolResult:
    _session, executor = catalog.current()
    progress = _progress_reporter(server)
    response = await executor.execute(package, spec, arguments, progress=progress)
    if response.get("is_error"):
        return types.CallToolResult(content=_content(response.get("content") or []), isError=True)
    envelope = response.get("structuredContent") or {}
    execution_id = envelope.get("scagent_execution_id")
    if not isinstance(execution_id, str):
        raise ScagentSDKError("capability result has no execution id; nothing was committed")
    executor.commit(execution_id)
    return types.CallToolResult(content=_content(response.get("content") or []), isError=False)


def _progress_reporter(server: Server[Any, Any]) -> Any:
    """Forward a running step's output lines as MCP progress, when the client asked for it."""

    try:
        context = server.request_context
    except LookupError:
        return None
    token = context.meta.progressToken if context.meta else None
    if token is None:
        return None
    loop = asyncio.get_running_loop()
    count = 0

    def report(text: str) -> None:
        # Called from the compute worker's reader thread.
        nonlocal count
        count += 1
        coroutine = context.session.send_progress_notification(
            token, float(count), message=text.strip()[-500:] or None
        )
        asyncio.run_coroutine_threadsafe(coroutine, loop)

    return report


async def serve_stdio(server: Server[Any, Any], *, stdout: Any = None) -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    protocol = anyio.wrap_file(stdout) if stdout is not None else None
    async with stdio_server(stdout=protocol) as (read, write):
        await server.run(read, write, server.create_initialization_options())


def serve_http(server: Server[Any, Any], *, host: str, port: int) -> None:
    import contextlib

    import uvicorn
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.routing import Mount

    manager = StreamableHTTPSessionManager(app=server)

    async def handle(scope: Any, receive: Any, send: Any) -> None:
        await manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> Any:
        async with manager.run():
            yield

    app = Starlette(routes=[Mount("/mcp", app=handle)], lifespan=lifespan)
    uvicorn.run(app, host=host, port=port, log_level="warning")


def sessions_root_for(project: Path) -> Path:
    return project / "scagent_sessions"
