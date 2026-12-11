"""Trace how committed session outputs were made, as compact text for a reader or another agent.

Each committed capability result is a step with input and output files. Joining outputs to the
inputs of later steps gives a file --[step]--> file graph, walked upstream from the requested
targets. Reading is side-effect free: the checkpoint is read directly, never through a resume.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scagent.errors import ScagentError, SessionNotFoundError
from scagent.state.retention import read_state_without_opening

ARTIFACT_PATH = re.compile(r"artifacts/capabilities/[^\s\"')]+")
SHORT_ID = re.compile(r"\b[0-9a-f]{8}\b")
MAX_PARAM_CHARS = 80


@dataclass(frozen=True)
class Step:
    id: str
    record: dict[str, Any]  # the step's entry in state.json "artifacts"
    inputs: list[str]
    outputs: list[str]
    link: str  # how the inputs are known: recorded, inferred from code, external, none


def session_relative(path: str) -> str:
    """Recorded paths may point at the session's original location; keep the artifacts/ tail."""
    match = ARTIFACT_PATH.search(path)
    return match.group(0).rstrip("/") if match else path


def read_step(step_id: str, record: dict[str, Any]) -> Step:
    arguments = record.get("arguments") or {}
    requested = (record.get("lineage") or {}).get("requested_input")
    outputs = [f"{record['path']}/{file['relative_path']}" for file in record.get("files", [])]
    if requested:
        return Step(step_id, record, [session_relative(requested)], outputs, "recorded")
    if "code" in arguments:
        # Custom code records no input, so take the artifact paths it reads.
        read = dict.fromkeys(ARTIFACT_PATH.findall(arguments["code"]))
        inputs = [path for path in read if path not in outputs]
        return Step(step_id, record, inputs, outputs, "inferred from code")
    if "path" in arguments:
        return Step(step_id, record, [arguments["path"]], outputs, "external")
    return Step(step_id, record, [], outputs, "none")


def find_session(target: str) -> Path:
    path = Path(target).resolve()
    for folder in [path, *path.parents]:
        if (folder / "state.json").is_file():
            return folder
    raise SessionNotFoundError(f"no state.json above {target}; pass --session")


def find_step(target: str, steps: dict[str, Step], producer: dict[str, str]) -> str:
    path = session_relative(target)
    for output, step_id in producer.items():
        if path == output or path.startswith(output + "/"):
            return step_id
    # figures/ and code/ copies carry the short execution ID at the end of their name.
    for short in reversed(SHORT_ID.findall(target)):
        matches = [step_id for step_id in steps if step_id.startswith(short)]
        if len(matches) == 1:
            return matches[0]
    raise ScagentError(f"cannot map {target!r} to a step; pass a file under artifacts/")


def upstream(
    step_ids: Iterable[str], steps: dict[str, Step], producer: dict[str, str]
) -> list[str]:
    """Every step the targets depend on, oldest first."""
    seen: set[str] = set()
    todo = list(step_ids)
    while todo:
        step = steps[todo.pop()]
        if step.id not in seen:
            seen.add(step.id)
            todo += [producer[path] for path in step.inputs if path in producer]
    return sorted(seen, key=lambda step_id: steps[step_id].record.get("input_state_revision", 0))


def parameters(record: dict[str, Any], session: Path) -> str:
    """Settings (defaults included) and counts the step recorded; IDs and long values omitted."""
    result = session / record["path"] / "result.json"
    used = json.loads(result.read_text())["details"] if result.is_file() else {}
    asked = {k: v for k, v in (record.get("arguments") or {}).items() if k not in ("code", "path")}
    return ", ".join(
        f"{key}={json.dumps(value)}"
        for key, value in {**asked, **used}.items()
        if not key.endswith("_id") and len(json.dumps(value)) <= MAX_PARAM_CHARS
    )


def render_lineage(targets: list[str], session: Path | None = None) -> str:
    session = (session or find_session(targets[0])).resolve()
    state = read_state_without_opening(session)
    if not state:
        raise SessionNotFoundError(f"no readable state.json in {session}")
    steps = {sid: read_step(sid, record) for sid, record in state.get("artifacts", {}).items()}
    producer = {path: step.id for step in steps.values() for path in step.outputs}
    order = upstream((find_step(target, steps, producer) for target in targets), steps, producer)

    def name(path: str) -> str:  # file@step keeps repeated names like analysis.py apart
        return f"{Path(path).name}@{producer[path][:8]}" if path in producer else path

    lines = [
        f"# Lineage of {', '.join(Path(target).name for target in targets)}",
        "",
        f"Session: {session}",
        "- Steps run oldest first. `file@id` is a file written by step `id`.",
        "- params: settings used (defaults included) and counts recorded; long values omitted.",
        "- More on step `id`: artifacts/capabilities/*--<id>*/result.json for the full record,",
        "  `grep <id> events.jsonl` for when it ran. Package versions are listed at the end.",
        "",
    ]
    environments: dict[str, dict[str, Any]] = {}
    for number, step_id in enumerate(order, 1):
        step, record = steps[step_id], steps[step_id].record
        env = record.get("environment") or {}
        environments[env.get("name", "unknown")] = env
        source = "" if step.link == "recorded" else f" ({step.link})"
        lines += [
            f"{number}. {record['tool_name']} [{step.id[:8]}]",
            f"   skill: {record['skill_id']} {record['skill_version']}; "
            f"env: {env.get('name', 'unknown')}",
            f"   in: {', '.join(map(name, step.inputs)) or 'none'}{source}",
            f"   out: {', '.join(Path(path).name for path in step.outputs)}",
            f"   did: {record.get('summary', '')}",
        ]
        params = parameters(record, session)
        if params:
            lines.append(f"   params: {params}")
        if "code" in (record.get("arguments") or {}):
            lines.append(f"   code: {record['path']}/analysis.py")
        lines.append("")
    lines.append("Environments:")
    for env_name, env in environments.items():
        versions = ", ".join(f"{k} {v}" for k, v in (env.get("module_versions") or {}).items())
        lines.append(f"- {env_name}: {versions or 'versions not recorded'}")
    return "\n".join(lines) + "\n"
