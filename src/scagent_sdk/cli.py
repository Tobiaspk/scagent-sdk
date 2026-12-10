"""Command line: run scagent's MCP server, and inspect analyses, skills, and environments."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from scagent_sdk.capabilities.readiness import (
    probe_environments,
    probe_packages,
)
from scagent_sdk.capabilities.registry import CapabilityRegistry
from scagent_sdk.errors import EnvironmentProfileError, ScagentSDKError
from scagent_sdk.execution import EnvironmentBroker, EnvironmentRegistry
from scagent_sdk.session import AnalysisSession
from scagent_sdk.state.retention import propose_prune, read_state_without_opening
from scagent_sdk.state.store import SessionStore


def _default_sessions_root() -> Path:
    configured = os.environ.get("SCAGENT_SDK_SESSIONS_DIR")
    return Path(configured).expanduser() if configured else Path.cwd() / "scagent_sessions"


def _load_project_environment() -> Path | None:
    configured = os.environ.get("SCAGENT_SDK_ENV_FILE")
    if configured:
        candidate = Path(configured).expanduser().resolve()
    else:
        project_root = Path(
            os.environ.get("SCAGENT_SDK_PROJECT_ROOT", Path(__file__).resolve().parents[2])
        ).expanduser()
        candidate = (project_root / ".env").resolve()
    if not candidate.is_file():
        return None
    load_dotenv(candidate, override=False)
    return candidate


def _default_skills_root() -> Path:
    configured = os.environ.get("SCAGENT_SDK_SKILLS_DIR")
    if configured:
        return Path(configured).expanduser()
    working_skills = Path.cwd() / ".claude" / "skills"
    if working_skills.is_dir():
        return working_skills
    project_skills = Path(__file__).resolve().parents[2] / ".claude" / "skills"
    if project_skills.is_dir():
        return project_skills
    return Path(str(files("scagent_sdk") / "skills"))


def _default_environments_file() -> Path | None:
    configured = os.environ.get("SCAGENT_SDK_ENVIRONMENTS_FILE")
    if configured:
        return Path(configured).expanduser()
    candidate = Path(__file__).resolve().parents[2] / "configs" / "environments" / "iris.toml"
    return candidate if candidate.is_file() else None


def _sessions_root(args: argparse.Namespace) -> Path:
    value = getattr(args, "sessions_root", None)
    return Path(value).expanduser() if value else _default_sessions_root()


def _skills_root(args: argparse.Namespace) -> Path:
    value = getattr(args, "skills_root", None)
    return Path(value).expanduser() if value else _default_skills_root()


def _environment_broker(args: argparse.Namespace) -> EnvironmentBroker | None:
    value = getattr(args, "environments_file", None)
    path = Path(value).expanduser() if value else _default_environments_file()
    return EnvironmentBroker(EnvironmentRegistry.from_path(path)) if path else None


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _cmd_session_new(args: argparse.Namespace) -> int:
    session = AnalysisSession.create(_sessions_root(args), title=args.title)
    _print_json(session.summary())
    return 0


def _cmd_session_list(args: argparse.Namespace) -> int:
    items = [item.to_dict() for item in SessionStore.list_sessions(_sessions_root(args))]
    _print_json(items)
    return 0


def _cmd_session_show(args: argparse.Namespace) -> int:
    session = AnalysisSession.resume(_sessions_root(args), args.session_id)
    value = session.summary()
    value["events"] = [event.to_dict() for event in session.store.events()]
    _print_json(value)
    return 0


def _cmd_session_storage(args: argparse.Namespace) -> int:
    """Report artifact storage and what an unreachable-version prune would actually reclaim.

    Observes without mutating: the checkpoint is read directly rather than through
    ``AnalysisSession.resume``, which would take the session lock, replay events, rewrite
    ``state.json``, possibly migrate and append an event, and refresh the derived output view.

    Totals are segregated by whether a session's topology can be trusted. Summing every candidate
    would put an unverified figure in the most prominent position, which is how a report that warns
    correctly still misleads.
    """

    root = _sessions_root(args)
    session_ids = (
        [args.session_id]
        if args.session_id
        else [item.session_id for item in SessionStore.list_sessions(root)]
    )
    reports = []
    for session_id in session_ids:
        state = read_state_without_opening(root.expanduser() / session_id)
        reports.append(
            propose_prune(
                root.expanduser() / session_id,
                session_id=session_id,
                lineage=state.get("lineage") or {},
                artifacts=state.get("artifacts") or {},
            ).to_dict()
        )
    if args.session_id:
        _print_json(reports[0])
        return 0

    def _sum(rows: list[dict[str, Any]], block: str, *keys: str) -> dict[str, int]:
        return {key: sum(row[block][key] for row in rows) for key in keys}

    trusted = [row for row in reports if row["notes"].get("topology_reliable")]
    untrusted = [row for row in reports if not row["notes"].get("topology_reliable")]
    _print_json(
        {
            "sessions": reports,
            "totals": _sum(
                reports, "session_total", "apparent_bytes", "unique_bytes", "files"
            ),
            # The only figure a prune may act on.
            "verified_reclaimable": _sum(
                trusted, "candidate_total", "apparent_bytes", "shared_bytes", "reclaimable_bytes"
            )
            | {"sessions": len(trusted)},
            # Reported separately and never added to the above: these sessions' topology cannot
            # identify abandoned work, so their candidates are not evidence of anything.
            "unverified_excluded": _sum(
                untrusted, "candidate_total", "apparent_bytes", "reclaimable_bytes"
            )
            | {
                "sessions": len(untrusted),
                "session_ids": [row["session_id"] for row in untrusted],
            },
        }
    )
    return 0


def _cmd_session_fork(args: argparse.Namespace) -> int:
    session = AnalysisSession.resume(_sessions_root(args), args.session_id)
    forked = session.fork(title=args.title, session_id=args.new_session_id)
    _print_json(forked.summary())
    return 0


def _cmd_capability_list(args: argparse.Namespace) -> int:
    packages = CapabilityRegistry(_skills_root(args)).discover()
    _print_json(
        [
            package.manifest.to_dict()
            | {
                "root": str(package.root),
                "instructions_path": str(package.instructions_path),
                "fingerprint": package.fingerprint,
            }
            for package in packages
        ]
    )
    return 0


def _cmd_capability_validate(args: argparse.Namespace) -> int:
    registry = CapabilityRegistry(_skills_root(args))
    packages = registry.discover()
    skills = registry.skills()
    readiness = probe_packages(packages, broker=_environment_broker(args))
    _print_json(
        {
            "status": "pass",
            "skills_root": str(_skills_root(args).expanduser().resolve()),
            "skills": len(skills),
            "executable_skills": len(packages),
            "tools": sum(len(package.manifest.tools) for package in packages),
            "readiness": [report.to_dict() for report in readiness],
        }
    )
    return 0


def _cmd_doctor_environment(args: argparse.Namespace) -> int:
    broker = _environment_broker(args)
    if broker is None:
        raise ScagentSDKError("no environment profile file is configured")
    results = broker.probe_all()
    _print_json(results)
    return 0 if all(item.get("available", True) for item in results) else 1


def _add_sessions_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sessions-root",
        help="session storage directory (default: $SCAGENT_SDK_SESSIONS_DIR or ./scagent_sessions)",
    )


def _add_skills_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--skills-root",
        help="skill-package directory (default: $SCAGENT_SDK_SKILLS_DIR or ./.claude/skills)",
    )


def _add_environments_file(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--environments-file",
        help="logical execution environments (default: $SCAGENT_SDK_ENVIRONMENTS_FILE)",
    )

def _build_server(args: argparse.Namespace) -> Any:
    from scagent_sdk.server import AnalysisCatalog, build_server

    try:
        broker = _environment_broker(args)
    except EnvironmentProfileError as exc:
        # Serve anyway: in-process tools still work, and compute tools say what is missing.
        print(f"scagent: compute environments unavailable: {exc}", file=sys.stderr)
        broker = None
    registry = CapabilityRegistry(_skills_root(args))
    packages = registry.discover()
    catalog = AnalysisCatalog(
        _sessions_root(args),
        environment_broker=broker,
        readiness=probe_packages(packages, broker=broker),
        environments=probe_environments(packages, broker=broker),
        capabilities=[
            {
                "id": package.manifest.skill_id,
                "version": package.manifest.version,
                "fingerprint": package.fingerprint,
                "tools": [tool.name for tool in package.manifest.tools],
            }
            for package in packages
        ],
    )
    return build_server(registry, catalog, packages=packages)


def _cmd_mcp(args: argparse.Namespace) -> int:
    from scagent_sdk.server import serve_stdio

    # stdout is the MCP channel. Keep a private copy of it for the protocol and point fd 1 at
    # stderr, so nothing else (a skill's print, a library warning, a child process) can corrupt it.
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    protocol = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)
    server = _build_server(args)
    asyncio.run(serve_stdio(server, stdout=protocol))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from scagent_sdk.server import serve_http

    server = _build_server(args)
    print(f"scagent MCP server at http://{args.host}:{args.port}/mcp", file=sys.stderr)
    serve_http(server, host=args.host, port=args.port)
    return 0


def _add_server_options(parser: argparse.ArgumentParser) -> None:
    _add_sessions_root(parser)
    _add_skills_root(parser)
    _add_environments_file(parser)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scagent-sdk")
    commands = parser.add_subparsers(dest="command", required=True)

    mcp = commands.add_parser("mcp", help="serve scagent to an MCP client over stdio")
    _add_server_options(mcp)
    mcp.set_defaults(handler=_cmd_mcp)

    serve = commands.add_parser("serve", help="serve scagent over streamable HTTP at /mcp")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    _add_server_options(serve)
    serve.set_defaults(handler=_cmd_serve)

    session = commands.add_parser("session", help="inspect durable analyses")
    actions = session.add_subparsers(dest="session_command", required=True)

    new = actions.add_parser("new", help="create an analysis")
    new.add_argument("--title", required=True)
    _add_sessions_root(new)
    new.set_defaults(handler=_cmd_session_new)

    listing = actions.add_parser("list", help="list analyses")
    _add_sessions_root(listing)
    listing.set_defaults(handler=_cmd_session_list)

    show = actions.add_parser("show", help="show state and events")
    show.add_argument("session_id")
    _add_sessions_root(show)
    show.set_defaults(handler=_cmd_session_show)

    storage = actions.add_parser(
        "storage", help="report artifact storage and what a prune would reclaim (read-only)"
    )
    storage.add_argument(
        "session_id", nargs="?", help="one session; omit to report every session"
    )
    _add_sessions_root(storage)
    storage.set_defaults(handler=_cmd_session_storage)

    fork = actions.add_parser("fork", help="branch an analysis")
    fork.add_argument("session_id")
    fork.add_argument("--title", required=True)
    fork.add_argument("--new-session-id")
    _add_sessions_root(fork)
    fork.set_defaults(handler=_cmd_session_fork)

    capability = commands.add_parser("capability", help="inspect executable skill packages")
    capability_actions = capability.add_subparsers(dest="capability_command", required=True)
    capability_list = capability_actions.add_parser("list")
    _add_skills_root(capability_list)
    capability_list.set_defaults(handler=_cmd_capability_list)
    capability_validate = capability_actions.add_parser("validate")
    _add_skills_root(capability_validate)
    _add_environments_file(capability_validate)
    capability_validate.set_defaults(handler=_cmd_capability_validate)

    doctor = commands.add_parser("doctor", help="run diagnostics")
    doctor_actions = doctor.add_subparsers(dest="doctor_command", required=True)
    doctor_environment = doctor_actions.add_parser(
        "environment", help="verify configured scientific Python and GPU environments"
    )
    _add_environments_file(doctor_environment)
    doctor_environment.set_defaults(handler=_cmd_doctor_environment)
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_project_environment()
    args = _parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except ScagentSDKError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
