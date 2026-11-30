"""Serve every capability as one stdio MCP server, so a Claude Code plugin can load scagent."""

from __future__ import annotations

from typing import Any

from scagent_sdk.capabilities.assembly import CapabilityAssembler
from scagent_sdk.capabilities.instructions import render_skill_instructions


def build_server(assembler: CapabilityAssembler, notice: str = "") -> Any:
    """One MCP server with the same floor gate and commit the SDK hooks apply in-process."""

    sdk = assembler._sdk()
    extensions = assembler.assemble()
    tools = []
    for package in assembler.registry.discover():
        for spec in package.manifest.tools:
            handler = assembler._handler(package, spec)
            gate = assembler._pre_tool_hook(spec.floors)

            async def call(
                arguments: dict[str, Any], handler: Any = handler, gate: Any = gate
            ) -> dict[str, Any]:
                decision = (await gate({}, None, {}))["hookSpecificOutput"]
                if decision["permissionDecision"] == "deny":
                    text = decision["permissionDecisionReason"]
                    return {"content": [{"type": "text", "text": text}], "is_error": True}
                response: dict[str, Any] = await handler(arguments)
                # Mirrors PostToolUse, which fires only for successful calls.
                if not response.get("is_error"):
                    assembler.executor.commit_from_hook({"tool_response": response})
                return response

            tools.append(sdk.tool(spec.name, spec.description, spec.input_schema)(call))
    server = sdk.create_sdk_mcp_server("scagent", tools=tools)["instance"]
    # Keep only the readiness block; the plugin's Skill tool already serves every SKILL.md.
    skills_text = render_skill_instructions(assembler.registry.skills())
    readiness = extensions.system_prompt_suffix.removesuffix(skills_text).strip()
    server.instructions = "\n\n".join(part for part in (notice, readiness) if part) or None
    return server


async def serve(assembler: CapabilityAssembler, notice: str = "") -> None:
    from mcp.server.stdio import stdio_server

    server = build_server(assembler, notice)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
