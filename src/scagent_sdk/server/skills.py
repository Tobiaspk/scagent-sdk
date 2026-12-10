"""Skills served over MCP: the ``io.modelcontextprotocol/skills`` extension, ``skill://``
resources, and the ``read_skill`` tool, all from the same files in each skill directory.

A client that supports the extension lists the skills natively and loads one when the task needs
it. Only the guidance is served (``SKILL.md`` and ``references/``): scripts run through the
capability tools, never directly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from scagent_sdk.capabilities.registry import CapabilityRegistry

EXTENSION = "io.modelcontextprotocol/skills"
SCHEME = "skill://"
TTL_MS = 300_000
_SERVED_DIRECTORIES = ("references",)
_MIME = {".md": "text/markdown", ".txt": "text/plain", ".json": "application/json"}


@dataclass(frozen=True)
class ServedSkill:
    name: str
    root: Path
    frontmatter: dict[str, str]
    files: tuple[str, ...]  # SKILL.md first

    @property
    def description(self) -> str:
        return self.frontmatter.get("description", "")


def uri(name: str, path: str = "SKILL.md") -> str:
    return f"{SCHEME}{name}/{path}"


def _frontmatter(text: str) -> dict[str, str]:
    _, head, _body = text.split("---", 2)
    data = yaml.safe_load(head) or {}
    return {str(key): str(value) for key, value in data.items()}


def load_skills(registry: CapabilityRegistry) -> tuple[ServedSkill, ...]:
    skills = []
    for discovered in registry.skills():
        root = discovered.root
        files = ["SKILL.md"]
        for directory in _SERVED_DIRECTORIES:
            files.extend(
                sorted(
                    str(path.relative_to(root))
                    for path in (root / directory).rglob("*")
                    if path.is_file() and path.suffix in _MIME
                )
            )
        frontmatter = _frontmatter((root / "SKILL.md").read_text(encoding="utf-8"))
        skills.append(ServedSkill(discovered.name, root, frontmatter, tuple(files)))
    return tuple(skills)


class SkillCatalog:
    def __init__(self, registry: CapabilityRegistry):
        self.skills = {skill.name: skill for skill in load_skills(registry)}

    def names(self) -> list[str]:
        return sorted(self.skills)

    def read(self, name: str, path: str = "SKILL.md") -> tuple[str, str]:
        """A served file's text and MIME type. Raises KeyError naming what can be read."""

        skill = self.skills.get(name)
        if skill is None:
            raise KeyError(f"unknown skill {name!r}; skills: {', '.join(self.names())}")
        if path not in skill.files:
            raise KeyError(
                f"{path!r} is not a file of skill {name!r}; files: {', '.join(skill.files)}"
            )
        target = skill.root / path
        return target.read_text(encoding="utf-8"), _MIME.get(target.suffix, "text/plain")

    def resolve(self, address: str) -> tuple[str, str] | None:
        if not address.startswith(SCHEME):
            return None
        name, _, path = address[len(SCHEME) :].partition("/")
        skill = self.skills.get(name)
        if skill is None or path not in skill.files:
            return None
        return name, path

    def entry(self, name: str) -> dict[str, Any]:
        """A skill as ``skills/list`` gives it: its URI, frontmatter, and every served file."""

        skill = self.skills[name]
        resources = []
        for path in skill.files:
            data = (skill.root / path).read_bytes()
            resources.append(
                {
                    "uri": uri(name, path),
                    "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                }
            )
        return {"uri": uri(name), "frontmatter": dict(skill.frontmatter), "resources": resources}

    def resources(self) -> list[tuple[str, str, str | None, str]]:
        """(name, uri, description, mime) for every served file."""

        listed = []
        for skill in self.skills.values():
            for path in skill.files:
                listed.append(
                    (
                        f"{skill.name}/{path}",
                        uri(skill.name, path),
                        skill.description if path == "SKILL.md" else None,
                        _MIME.get(Path(path).suffix, "text/plain"),
                    )
                )
        return listed
