"""Floors are declared by skills; the core only evaluates them."""

from __future__ import annotations

from pathlib import Path

import pytest

from scagent_sdk.capabilities.registry import CapabilityRegistry, SkillDeclarations
from scagent_sdk.contracts.state import SessionState
from scagent_sdk.errors import CapabilityManifestError
from scagent_sdk.floors import Floor, FloorEvaluator
from scagent_sdk.session import AnalysisSession

SKILLS_ROOT = Path(__file__).parents[2] / ".claude" / "skills"
EMPTY = SessionState(session_id="s", created_at="t", updated_at="t")
EVALUATOR = FloorEvaluator(CapabilityRegistry(SKILLS_ROOT).discover()[0].declarations.floors)


def test_cellbender_suitability_is_bound_to_current_dataset_identity(tmp_path: Path) -> None:
    session = AnalysisSession.create(tmp_path / "sessions", title="cellbender floor")
    evaluator = EVALUATOR
    session.store.record(
        "test.validation",
        state_patch={
            "facts": {
                "dataset": {"path": "/data/raw.h5", "fingerprint": "sha256:raw-a"},
                "ambient_background": {
                    "input_validation": {
                        "status": "suitable",
                        "input_path": "/data/raw.h5",
                        "dataset_fingerprint": "sha256:raw-a",
                    }
                },
            }
        },
    )

    assert evaluator.evaluate(session.store.state, "cellbender_input_suitable") is None

    session.store.record(
        "test.dataset_changed",
        state_patch={"facts": {"dataset": {"fingerprint": "sha256:raw-b"}}},
    )

    failure = evaluator.evaluate(session.store.state, "cellbender_input_suitable")
    assert failure is not None
    assert "stale" in failure.reason


def test_cellbender_suitability_rejects_different_path_and_unsuitable_status(
    tmp_path: Path,
) -> None:
    session = AnalysisSession.create(tmp_path / "sessions", title="cellbender refusal")
    evaluator = EVALUATOR
    session.store.record(
        "test.validation",
        state_patch={
            "facts": {
                "dataset": {"path": "/data/raw.h5", "fingerprint": "sha256:raw"},
                "ambient_background": {
                    "input_validation": {
                        "status": "unsuitable",
                        "input_path": "/data/filtered.h5",
                        "dataset_fingerprint": "sha256:raw",
                    }
                },
            }
        },
    )

    assert evaluator.evaluate(session.store.state, "cellbender_input_suitable") is not None


def test_doublet_evidence_is_bound_to_current_cells_and_counts(tmp_path: Path) -> None:
    session = AnalysisSession.create(tmp_path / "sessions", title="doublet floor")
    evaluator = EVALUATOR
    session.store.record(
        "test.doublets",
        state_patch={
            "facts": {
                "analysis": {
                    "cell_set": {"id": "cells-a"},
                    "count_representation": {"id": "counts-a"},
                },
                "doublets": {
                    "evidence": {
                        "status": "complete",
                        "evidence_id": "doublets-a",
                        "cell_set_id": "cells-a",
                        "count_representation_id": "counts-a",
                        "annotated_path": "/data/doublets.h5ad",
                    }
                },
            }
        },
    )

    assert evaluator.evaluate(session.store.state, "current_doublet_evidence") is None
    session.store.record(
        "test.new_cells",
        state_patch={"facts": {"analysis": {"cell_set": {"id": "cells-b"}}}},
    )
    failure = evaluator.evaluate(session.store.state, "current_doublet_evidence")
    assert failure is not None
    assert "stale" in failure.reason


def test_dataset_identity_requires_a_fingerprint(tmp_path: Path) -> None:
    session = AnalysisSession.create(tmp_path / "sessions", title="identity floor")
    assert EVALUATOR.evaluate(session.store.state, "dataset_identity") is not None
    session.store.record(
        "test.inspected", state_patch={"facts": {"dataset": {"fingerprint": "sha256:a"}}}
    )
    assert EVALUATOR.evaluate(session.store.state, "dataset_identity") is None


def test_an_undeclared_floor_fails_closed() -> None:
    failure = FloorEvaluator({}).evaluate(EMPTY, "current_cluster_qc")

    assert failure is not None
    assert "fails closed" in failure.reason


def test_absent_facts_never_match_each_other() -> None:
    """same_as compares two facts; both missing must not count as agreement."""

    floor = Floor.from_dict(
        "bound",
        {
            "reason": "unbound",
            "fix": "bind it",
            "require": [{"fact": "evidence.cell_set_id", "same_as": "analysis.cell_set.id"}],
        },
    )
    assert FloorEvaluator({"bound": floor}).evaluate(EMPTY, "bound") is not None


def test_floor_declarations_are_checked_when_skills_are_discovered() -> None:
    with pytest.raises(CapabilityManifestError, match="unknown requirement keys"):
        Floor.from_dict("x", {"reason": "r", "fix": "f", "require": [{"fact": "a", "lt": 1}]})
    with pytest.raises(CapabilityManifestError, match="at least one requirement"):
        Floor.from_dict("x", {"reason": "r", "fix": "f", "require": []})
    assert SkillDeclarations().floors == {}


def test_only_the_wired_floors_are_declared() -> None:
    """Floors no tool requires were deleted rather than kept as unenforced promises."""

    packages = CapabilityRegistry(SKILLS_ROOT).discover()
    required = {
        name for package in packages for tool in package.manifest.tools for name in tool.floors
    }
    assert set(packages[0].declarations.floors) == required
