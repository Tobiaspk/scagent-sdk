"""Capability calls that outlive their request: MCP tasks, and a handle for other clients.

Every capability call starts the same way, in a worker thread, so the server keeps answering while
compute runs. If it finishes within a short wait it is answered directly. Otherwise a client that
declared the ``io.modelcontextprotocol/tasks`` extension gets a task and follows it itself; any
other client gets an execution id to pass to ``get_execution``. Nothing here names a tool: whether
a call becomes a task depends only on how long it actually takes.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import mcp_types as types

TASKS_EXTENSION = "io.modelcontextprotocol/tasks"
CLIENT_CAPABILITIES_META = "io.modelcontextprotocol/clientCapabilities"
POLL_MS_FIRST_MINUTE = 2_000
POLL_MS_LATER = 10_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def declared_extensions(ctx: Any) -> set[str]:
    """Extensions the client declared, in this request's envelope or at initialize."""

    names: set[str] = set()
    meta = getattr(ctx, "meta", None)
    if isinstance(meta, dict):
        declared = meta.get(CLIENT_CAPABILITIES_META) or {}
        if isinstance(declared, dict):
            names.update(declared.get("extensions") or {})
    session_capabilities = getattr(getattr(ctx, "session", None), "client_capabilities", None)
    names.update(getattr(session_capabilities, "extensions", None) or {})
    return names


def wants_tasks(ctx: Any) -> bool:
    return TASKS_EXTENSION in declared_extensions(ctx)


@dataclass
class Execution:
    execution_id: str
    tool_name: str
    analysis_id: str
    advances_version: bool
    future: asyncio.Future[types.CallToolResult]
    cancel: Callable[[], bool]
    created_at: str = field(default_factory=_now)
    started: float = field(default_factory=time.monotonic)
    status_message: str = "running"
    as_task: bool = False

    @property
    def done(self) -> bool:
        return self.future.done()

    def result(self) -> types.CallToolResult:
        return self.future.result()

    def task(self) -> dict[str, Any]:
        """The task as the extension describes it, with its result once it has ended."""

        elapsed = time.monotonic() - self.started
        task: dict[str, Any] = {
            "taskId": self.execution_id,
            "createdAt": self.created_at,
            "lastUpdatedAt": _now(),
            "ttlMs": None,
            "pollIntervalMs": POLL_MS_FIRST_MINUTE if elapsed < 60 else POLL_MS_LATER,
        }
        if not self.done:
            return task | {"status": "working", "statusMessage": self.status_message}
        if self.future.cancelled():
            return task | {"status": "cancelled", "statusMessage": f"{self.tool_name} was stopped"}
        result = self.result()
        ended = "failed" if result.is_error else "finished"
        return task | {
            "status": "completed",
            "statusMessage": f"{self.tool_name} {ended}",
            "result": result.model_dump(mode="json", by_alias=True, exclude_none=True),
        }


class ExecutionBoard:
    """The capability calls this server has started and not yet forgotten."""

    def __init__(self) -> None:
        self._executions: dict[str, Execution] = {}

    def start(
        self,
        *,
        execution_id: str,
        tool_name: str,
        analysis_id: str,
        advances_version: bool,
        work: Coroutine[Any, Any, types.CallToolResult],
        cancel: Callable[[], bool],
    ) -> Execution:
        future = asyncio.ensure_future(work)
        execution = Execution(
            execution_id, tool_name, analysis_id, advances_version, future, cancel
        )
        self._executions[execution_id] = execution
        return execution

    def get(self, execution_id: str) -> Execution | None:
        return self._executions.get(execution_id)

    def running_version_change(self, analysis_id: str) -> Execution | None:
        """A running call that will produce the analysis's next dataset version, if any."""

        return next(
            (
                item
                for item in self._executions.values()
                if item.analysis_id == analysis_id and item.advances_version and not item.done
            ),
            None,
        )

    @staticmethod
    async def wait(execution: Execution, seconds: float) -> bool:
        """Wait up to ``seconds`` for the call to end; True if it has."""

        if not execution.done:
            await asyncio.wait({execution.future}, timeout=max(0.0, seconds))
        return execution.done
