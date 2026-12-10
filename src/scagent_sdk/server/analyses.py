"""Which analysis in a project folder the server is working on.

An analysis is a durable scientific session under the project's sessions folder. The open one is
recorded in that folder (``.open-analysis``), not in any chat, so a new conversation or a restarted
client continues the same analysis until someone opens or starts a different one.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from scagent_sdk.capabilities.executor import CapabilityExecutor
from scagent_sdk.capabilities.readiness import EnvironmentReadiness, ReadinessReport
from scagent_sdk.errors import ScagentSDKError
from scagent_sdk.execution.broker import EnvironmentBroker
from scagent_sdk.session import AnalysisSession
from scagent_sdk.state.store import SessionStore

OPEN_POINTER = ".open-analysis"


class NoOpenAnalysis(ScagentSDKError):
    """A capability was called before any analysis was started or opened."""


class AnalysisCatalog:
    def __init__(
        self,
        sessions_root: Path,
        *,
        environment_broker: EnvironmentBroker | None = None,
        readiness: tuple[ReadinessReport, ...] = (),
        environments: tuple[EnvironmentReadiness, ...] = (),
        capabilities: list[dict[str, Any]] | None = None,
    ):
        self.sessions_root = sessions_root
        self.environment_broker = environment_broker
        self.readiness = readiness
        self.environments = environments
        self.capabilities = capabilities or []
        self._session: AnalysisSession | None = None
        self._executor: CapabilityExecutor | None = None

    @property
    def pointer_path(self) -> Path:
        return self.sessions_root / OPEN_POINTER

    def list(self) -> list[dict[str, Any]]:
        if not self.sessions_root.is_dir():
            return []
        open_id = self._recorded_open_id()
        return [
            {
                "analysis_id": item.session_id,
                "title": item.title,
                "created_at": item.created_at,
                "updated_at": item.updated_at,
                "open": item.session_id == open_id,
            }
            for item in SessionStore.list_sessions(self.sessions_root)
        ]

    def start(self, title: str) -> AnalysisSession:
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        session = AnalysisSession.create(self.sessions_root, title=title)
        self._activate(session)
        return session

    def open(self, analysis_id: str) -> AnalysisSession:
        if self._session is not None and self._session.session_id == analysis_id:
            # Already open: re-activating would re-run pending recovery, which would quarantine
            # the staging directory of a step that is still running.
            return self._session
        session = AnalysisSession.resume(self.sessions_root, analysis_id)
        self._activate(session)
        return session

    def current(self) -> tuple[AnalysisSession, CapabilityExecutor]:
        """The open analysis and its executor, reopening the recorded one after a restart."""

        if self._session is None:
            recorded = self._recorded_open_id()
            if recorded is None:
                raise NoOpenAnalysis(
                    f"No analysis is open in {self.sessions_root}. Call start_analysis for new "
                    "work, or list_analyses and open_analysis to continue an existing one."
                )
            self.open(recorded)
        assert self._session is not None and self._executor is not None
        return self._session, self._executor

    def current_or_none(self) -> AnalysisSession | None:
        try:
            return self.current()[0]
        except NoOpenAnalysis:
            return None

    def _activate(self, session: AnalysisSession) -> None:
        executor = CapabilityExecutor(session, environment_broker=self.environment_broker)
        executor.recover_pending()
        self._record_host(session)
        self._session, self._executor = session, executor
        self._write_pointer(session.session_id)

    def _record_host(self, session: AnalysisSession) -> None:
        """Record what this host could run when the analysis was opened, for provenance."""

        if self.readiness or self.environments:
            session.store.record(
                "capability.readiness_probed",
                payload={
                    "reports": [report.to_dict() for report in self.readiness],
                    "environments": [report.to_dict() for report in self.environments],
                },
            )
        if self.capabilities:
            session.store.record(
                "capability.registry_assembled",
                payload={"skills": self.capabilities},
            )

    def _recorded_open_id(self) -> str | None:
        try:
            value = json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        analysis_id = value.get("analysis_id") if isinstance(value, dict) else None
        if not isinstance(analysis_id, str):
            return None
        return analysis_id if (self.sessions_root / analysis_id).is_dir() else None

    def _write_pointer(self, analysis_id: str) -> None:
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.sessions_root, prefix=".open-analysis.")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump({"analysis_id": analysis_id}, stream)
        os.replace(temporary, self.pointer_path)
