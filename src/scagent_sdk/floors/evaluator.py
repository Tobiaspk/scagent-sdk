"""Evaluate scientific floors declared by skills against the analysis's recorded facts.

A floor is a named list of checks on recorded facts, written in a skill's ``capability.yaml``.
This module only knows how to evaluate a check; which facts matter, and why, belongs to the skill
that records them. Every check fails closed: a fact that is absent never satisfies it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scagent_sdk.contracts.state import SessionState
from scagent_sdk.errors import CapabilityManifestError

_ABSENT: Any = object()


def fact_at(facts: Mapping[str, Any], path: str) -> Any:
    """The value at a dotted path below ``facts``, or None if any step is missing."""

    value: Any = facts
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


@dataclass(frozen=True)
class FloorCheck:
    """One requirement on a recorded fact, addressed by a dotted path below ``facts``.

    With neither ``equals`` nor ``same_as`` the fact only has to be present and non-empty.
    """

    fact: str
    equals: Any = _ABSENT
    same_as: str | None = None

    def holds(self, facts: Mapping[str, Any]) -> bool:
        value = fact_at(facts, self.fact)
        if value is None or value in ("", {}, []):
            return False
        if self.equals is not _ABSENT:
            return bool(value == self.equals)
        if self.same_as is not None:
            return bool(value == fact_at(facts, self.same_as))
        return True

    @classmethod
    def from_dict(cls, value: Any, *, floor: str) -> FloorCheck:
        if not isinstance(value, Mapping) or not isinstance(value.get("fact"), str):
            raise CapabilityManifestError(f"floor {floor}: each requirement needs a 'fact' path")
        unknown = set(value) - {"fact", "equals", "same_as"}
        if unknown:
            raise CapabilityManifestError(
                f"floor {floor}: unknown requirement keys {sorted(unknown)}; "
                "use fact, optionally with equals or same_as"
            )
        if "equals" in value and "same_as" in value:
            raise CapabilityManifestError(f"floor {floor}: use equals or same_as, not both")
        same_as = value.get("same_as")
        if same_as is not None and not isinstance(same_as, str):
            raise CapabilityManifestError(f"floor {floor}: same_as must be a fact path")
        return cls(
            fact=str(value["fact"]),
            equals=value["equals"] if "equals" in value else _ABSENT,
            same_as=same_as,
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"fact": self.fact}
        if self.equals is not _ABSENT:
            data["equals"] = self.equals
        if self.same_as is not None:
            data["same_as"] = self.same_as
        return data


@dataclass(frozen=True)
class Floor:
    name: str
    reason: str
    fix: str
    require: tuple[FloorCheck, ...]

    @classmethod
    def from_dict(cls, name: str, value: Any) -> Floor:
        if not isinstance(value, Mapping):
            raise CapabilityManifestError(f"floor {name} must be a mapping")
        require = value.get("require")
        if not isinstance(require, Sequence) or isinstance(require, str) or not require:
            raise CapabilityManifestError(f"floor {name} must list at least one requirement")
        reason, fix = value.get("reason"), value.get("fix")
        if not isinstance(reason, str) or not reason.strip():
            raise CapabilityManifestError(f"floor {name} needs a reason")
        if not isinstance(fix, str) or not fix.strip():
            raise CapabilityManifestError(f"floor {name} needs a fix")
        return cls(
            name=name,
            reason=" ".join(reason.split()),
            fix=" ".join(fix.split()),
            require=tuple(FloorCheck.from_dict(item, floor=name) for item in require),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "fix": self.fix,
            "require": [check.to_dict() for check in self.require],
        }


@dataclass(frozen=True)
class FloorFailure:
    floor: str
    reason: str
    remediation: str


class FloorEvaluator:
    def __init__(self, floors: Mapping[str, Floor]):
        self.floors = floors

    def evaluate(self, state: SessionState, name: str) -> FloorFailure | None:
        floor = self.floors.get(name)
        if floor is None:
            return FloorFailure(
                name,
                f"No skill declares the floor {name!r}, so it fails closed.",
                "Declare it under floors: in the capability.yaml of the skill that owns its facts.",
            )
        if all(check.holds(state.facts) for check in floor.require):
            return None
        return FloorFailure(name, floor.reason, floor.fix)

    def failures(self, state: SessionState, names: tuple[str, ...]) -> tuple[FloorFailure, ...]:
        return tuple(failure for name in names if (failure := self.evaluate(state, name)))
