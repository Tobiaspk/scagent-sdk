"""Where analyses live, and which one this conversation is working on.

An analysis sits beside its data: starting one on ``/data/pbmc/pbmc.h5ad`` creates it in
``/data/pbmc/scagent/``, so every analysis of a dataset is kept with it, whichever folder the agent
was started from. When the data folder is not writable the analysis goes in ``~/.scagent/analyses``
instead. A small index in the scagent home remembers where each analysis is, so earlier work can
be listed and reopened from anywhere.

The open analysis belongs to this server, which is one conversation: a new conversation starts or
opens one explicitly, and two conversations never switch each other's analysis.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from scagent import home
from scagent.capabilities.executor import CapabilityExecutor
from scagent.capabilities.readiness import EnvironmentReadiness, ReadinessReport
from scagent.errors import ScagentError
from scagent.execution.broker import EnvironmentBroker
from scagent.session import AnalysisSession

FOLDER_BESIDE_DATA = "scagent"


class NoOpenAnalysis(ScagentError):
    """A capability was called before any analysis was started or opened."""


class AnalysisIndex:
    """Where each known analysis lives: ``{analysis_id: {"folder", "dataset"}}``, paths only."""

    def __init__(self, path: Path):
        self.path = path

    def entries(self) -> dict[str, dict[str, str]]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        analyses = value.get("analyses") if isinstance(value, dict) else None
        return analyses if isinstance(analyses, dict) else {}

    def add(self, analysis_id: str, folder: Path, dataset: str | None) -> None:
        with self._locked():
            entries = self.entries()
            entries[analysis_id] = {"folder": str(folder), "dataset": dataset or ""}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".analyses.")
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump({"analyses": entries}, stream, indent=2, sort_keys=True)
            os.replace(temporary, self.path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialise writers, so two conversations starting analyses never lose an entry."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_name(self.path.name + ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


def default_index() -> AnalysisIndex:
    return AnalysisIndex(home.home() / "analyses.json")


def indexed_folders() -> dict[str, Path]:
    """Known analyses that still exist: ``{analysis_id: folder}``."""

    return {
        analysis_id: Path(entry.get("folder", ""))
        for analysis_id, entry in default_index().entries().items()
        if _metadata(Path(entry.get("folder", ""))) is not None
    }


class AnalysisCatalog:
    def __init__(
        self,
        index: AnalysisIndex | None = None,
        *,
        fallback_root: Path | None = None,
        environment_broker: EnvironmentBroker | None = None,
        readiness: tuple[ReadinessReport, ...] = (),
        environments: tuple[EnvironmentReadiness, ...] = (),
        capabilities: list[dict[str, Any]] | None = None,
    ):
        self.index = index or default_index()
        self.fallback_root = fallback_root or home.home() / "analyses"
        self.environment_broker = environment_broker
        self.readiness = readiness
        self.environments = environments
        self.capabilities = capabilities or []
        self._session: AnalysisSession | None = None
        self._executor: CapabilityExecutor | None = None

    def list(self) -> list[dict[str, Any]]:
        """Every known analysis that still exists, most recently changed first."""

        items = []
        for analysis_id, entry in self.index.entries().items():
            folder = Path(entry.get("folder", ""))
            metadata = _metadata(folder)
            if metadata is None:
                continue
            items.append(
                {
                    "analysis_id": analysis_id,
                    "title": metadata.get("title"),
                    "dataset": entry.get("dataset") or None,
                    "folder": str(folder),
                    "created_at": metadata.get("created_at"),
                    "updated_at": metadata.get("updated_at"),
                    "open": self._session is not None and self._session.session_id == analysis_id,
                }
            )
        return sorted(items, key=lambda item: str(item["updated_at"]), reverse=True)

    def start(self, title: str, dataset: str) -> AnalysisSession:
        data = Path(dataset).expanduser().resolve()
        if not data.exists():
            raise ScagentError(f"dataset not found: {data}")
        root = data.parent / FOLDER_BESIDE_DATA
        beside_data = _writable(root)
        if not beside_data:
            root = self.fallback_root
        session = AnalysisSession.create(root, title=title)
        session.store.record(
            "analysis.placed",
            payload={
                "dataset": str(data),
                "folder": str(session.directory),
                "beside_data": beside_data,
            },
        )
        self.index.add(session.session_id, session.directory, str(data))
        self._activate(session)
        return session

    def open(self, analysis: str) -> AnalysisSession:
        """Open by analysis id, or by the path of an analysis folder (which is then indexed)."""

        folder = self._folder(analysis)
        if self._session is not None and self._session.directory == folder:
            # Already open: re-activating would re-run pending recovery, which would quarantine
            # the staging directory of a step that is still running.
            return self._session
        session = AnalysisSession.resume(folder.parent, folder.name)
        entry = self.index.entries().get(session.session_id, {})
        if Path(entry.get("folder", "")) != session.directory:
            self.index.add(session.session_id, session.directory, entry.get("dataset"))
        self._activate(session)
        return session

    def current(self) -> tuple[AnalysisSession, CapabilityExecutor]:
        if self._session is None or self._executor is None:
            raise NoOpenAnalysis(
                "No analysis is open in this conversation. Call start_analysis with the dataset "
                "for new work, or list_analyses and open_analysis to continue earlier work."
            )
        return self._session, self._executor

    def current_or_none(self) -> AnalysisSession | None:
        return self._session

    def _folder(self, analysis: str) -> Path:
        entry = self.index.entries().get(analysis)
        if entry is not None:
            folder = Path(entry.get("folder", ""))
        else:
            folder = Path(analysis).expanduser().resolve()
        if _metadata(folder) is None:
            raise ScagentError(
                f"no analysis {analysis!r}: give an id from list_analyses or an analysis folder"
            )
        return folder

    def _activate(self, session: AnalysisSession) -> None:
        executor = CapabilityExecutor(session, environment_broker=self.environment_broker)
        executor.recover_pending()
        self._record_host(session)
        self._session, self._executor = session, executor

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


def _metadata(folder: Path) -> dict[str, Any] | None:
    try:
        value = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _writable(root: Path) -> bool:
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return os.access(root, os.W_OK | os.X_OK)
