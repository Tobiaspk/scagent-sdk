"""The core knows no skill or tool by name.

Everything specific to a skill (its tools, the facts it owns, its floors, its output aliases) is
declared in that skill's capability.yaml. A skill or tool name in ``src/`` means some behavior only
works for skills the core was written to know about, which is how a new skill's fact ended up
unregistered and its results uncommittable.
"""

from __future__ import annotations

import re
from pathlib import Path

from scagent_sdk.capabilities.registry import CapabilityRegistry

REPO = Path(__file__).parents[2]
SOURCE = REPO / "src" / "scagent_sdk"
# The vocabulary sessions were recorded in before skills declared their own facts; frozen.
ALLOWED = {SOURCE / "state" / "legacy_v1.py"}


def _names() -> set[str]:
    registry = CapabilityRegistry(REPO / ".claude" / "skills")
    names = {skill.name for skill in registry.skills()}
    for package in registry.discover():
        names.update(tool.name for tool in package.manifest.tools)
    return names


def test_no_skill_or_tool_name_appears_in_the_core() -> None:
    patterns = {
        name: re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])") for name in _names()
    }
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        if path in ALLOWED:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            found.extend(
                f"{path.relative_to(REPO)}:{number}: {name}"
                for name, pattern in patterns.items()
                if pattern.search(line)
            )

    assert found == []


def test_every_name_the_instructions_mention_exists() -> None:
    """The server instructions may name tools and skills, but only ones that exist."""

    from scagent_sdk.server.app import _analysis_tools, base_instructions

    known = _names() | {tool.name for tool in _analysis_tools([])}
    arguments = {"resolved_input", "adopt_untracked", "branch_from"}
    mentioned = set(re.findall(r"`([a-z][a-z0-9_-]+)`", base_instructions()))

    assert mentioned - arguments - known == set()
