"""scagent's MCP server, driven by a real MCP client over in-memory streams."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from scagent_sdk.capabilities.registry import CapabilityRegistry
from scagent_sdk.server import AnalysisCatalog, build_server
from scagent_sdk.server.app import ANALYSIS_TOOLS
from scagent_sdk.session import AnalysisSession

SKILLS_ROOT = Path(__file__).parents[2] / ".claude" / "skills"
REGISTRY = CapabilityRegistry(SKILLS_ROOT)
PACKAGES = REGISTRY.discover()


def _run(sessions_root: Path, body: Callable[[ClientSession], Awaitable[Any]]) -> Any:
    server = build_server(REGISTRY, AnalysisCatalog(sessions_root), packages=PACKAGES)

    async def main() -> Any:
        async with create_connected_server_and_client_session(server) as client:
            return await body(client)

    return anyio.run(main)


def _text(result: Any) -> str:
    return "\n".join(block.text for block in result.content if block.type == "text")


def test_every_capability_and_analysis_tool_is_listed_once(tmp_path: Path) -> None:
    async def body(client: ClientSession) -> Any:
        return await client.list_tools()

    listed = [tool.name for tool in _run(tmp_path, body).tools]
    capabilities = [tool.name for package in PACKAGES for tool in package.manifest.tools]

    assert len(listed) == len(set(listed))
    assert set(listed) == set(capabilities) | {tool.name for tool in ANALYSIS_TOOLS}


def test_instructions_name_skills_and_make_no_false_floor_claims(tmp_path: Path) -> None:
    server = build_server(REGISTRY, AnalysisCatalog(tmp_path), packages=PACKAGES)
    instructions = server.instructions or ""

    assert "get_analysis_state" in instructions
    assert "- single-cell-qc" in instructions
    assert "floor-gated" not in instructions
    assert "hooks" not in instructions


def test_capability_before_any_analysis_is_refused_with_next_step(tmp_path: Path) -> None:
    async def body(client: ClientSession) -> Any:
        return await client.call_tool("inspect_dataset", {"path": str(tmp_path / "x.h5ad")})

    result = _run(tmp_path / "sessions", body)

    assert result.isError
    assert "start_analysis" in _text(result)


def test_open_analysis_survives_a_restart(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"

    async def start(client: ClientSession) -> Any:
        return await client.call_tool("start_analysis", {"title": "PBMC"})

    started = json.loads(_text(_run(sessions, start)))

    async def listing(client: ClientSession) -> Any:
        return await client.call_tool("list_analyses", {})

    analyses = json.loads(_text(_run(sessions, listing)))["analyses"]
    assert analyses == [
        analyses[0] | {"analysis_id": started["analysis_id"], "title": "PBMC", "open": True}
    ]

    async def state(client: ClientSession) -> Any:
        return await client.call_tool("get_analysis_state", {})

    restored = _run(sessions, state)
    assert not restored.isError
    assert started["analysis_id"] in _text(restored)


def test_capability_call_is_executed_and_committed(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    dataset = tmp_path / "sample.h5ad"
    dataset.write_bytes(b"\x89HDF\r\n\x1a\n" + b"data")

    async def body(client: ClientSession) -> Any:
        await client.call_tool("start_analysis", {"title": "inspect"})
        return await client.call_tool(
            "inspect_dataset", {"path": str(dataset), "hash_mode": "full"}
        )

    result = _run(sessions, body)

    assert not result.isError, _text(result)
    envelope = json.loads(result.content[0].text)
    (session_dir,) = [path for path in sessions.iterdir() if path.is_dir()]
    session = AnalysisSession.resume(sessions, session_dir.name)
    assert session.store.state.facts["dataset"]["format"]["byte_signature"] == "hdf5"
    assert envelope["scagent_execution_id"] in session.store.state.artifacts
    kinds = [event.kind for event in session.store.events()]
    assert kinds[-2:] == ["capability.result_staged", "capability.result_committed"]


def test_declared_floor_refuses_the_call_and_commits_nothing(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"

    async def body(client: ClientSession) -> Any:
        await client.call_tool("start_analysis", {"title": "floors"})
        return await client.call_tool(
            "remove_ambient_background", {"path": str(tmp_path / "raw_feature_bc_matrix.h5")}
        )

    result = _run(sessions, body)

    assert result.isError
    assert "scientific floor denied execution" in _text(result)
    (session_dir,) = [path for path in sessions.iterdir() if path.is_dir()]
    session = AnalysisSession.resume(sessions, session_dir.name)
    assert session.store.state.artifacts == {}


def test_read_skill_reads_guidance_and_stays_inside_the_skill(tmp_path: Path) -> None:
    async def body(client: ClientSession) -> Any:
        return (
            await client.call_tool("read_skill", {"skill": "single-cell-qc"}),
            await client.call_tool(
                "read_skill", {"skill": "single-cell-qc", "path": "../cluster-qc/SKILL.md"}
            ),
            await client.call_tool("read_skill", {"skill": "no-such-skill"}),
        )

    guidance, escape, unknown = _run(tmp_path, body)

    assert not guidance.isError
    assert "name: single-cell-qc" in _text(guidance)
    assert escape.isError
    assert unknown.isError
    assert "single-cell-qc" in _text(unknown)


def test_worker_progress_reaches_the_client_as_mcp_progress(tmp_path: Path, monkeypatch) -> None:
    import threading

    from scagent_sdk.capabilities.executor import CapabilityExecutor

    async def execute(self, package, tool, arguments, *, progress=None):  # type: ignore[no-untyped-def]
        # The broker calls progress from a reader thread, not the event loop.
        worker = threading.Thread(target=progress, args=("Epoch 3/10: 30%|###",))
        worker.start()
        worker.join()
        await anyio.sleep(0.05)
        return {"content": [{"type": "text", "text": "stopped"}], "is_error": True}

    monkeypatch.setattr(CapabilityExecutor, "execute", execute)
    received: list[str | None] = []

    async def on_progress(value: float, total: float | None, message: str | None) -> None:
        received.append(message)

    async def body(client: ClientSession) -> Any:
        await client.call_tool("start_analysis", {"title": "progress"})
        return await client.call_tool("train_scvi_latent", {}, progress_callback=on_progress)

    _run(tmp_path / "sessions", body)

    assert received == ["Epoch 3/10: 30%|###"]
