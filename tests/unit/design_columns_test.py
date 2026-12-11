"""describe_dataset reports how grouping columns relate, and what integrating over each erases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scagent_sdk.capabilities.registry import CapabilityRegistry

pd = pytest.importorskip("pandas")  # the describe helpers run in the compute environment


def _design() -> Any:
    skills_root = Path(__file__).parents[2] / ".claude" / "skills"
    package = next(
        package
        for package in CapabilityRegistry(skills_root).discover()
        if package.manifest.skill_id == "inspect-dataset"
    )
    tool = next(t for t in package.manifest.tools if t.name == "describe_dataset")
    return package.load_handler(tool).__globals__["design"]


def _obs() -> Any:
    """Nine samples: three patients crossed with three tissues; donor duplicates patient."""

    rows = [
        (f"{patient}-{tissue[0].upper()}", patient, tissue)
        for patient in ("KUL01", "KUL19", "KUL21")
        for tissue in ("tumor", "border", "normal")
    ]
    frame = pd.DataFrame(rows * 4, columns=["sample", "patient", "tissue"])
    frame["n_genes"] = range(len(frame))  # a per-cell measurement, never a design column
    frame["donor"] = frame["patient"]
    return frame


def test_design_columns_and_relations_are_facts_not_roles() -> None:
    design = _design()
    obs = _obs()
    columns = design.design_columns(obs)

    assert columns == ["sample", "patient", "tissue", "donor"]
    relations = {(r["a"], r["b"]): r["relation"] for r in design.column_relations(obs, columns)}
    assert relations[("sample", "patient")] == "nested"
    assert relations[("sample", "tissue")] == "nested"
    assert relations[("patient", "tissue")] == "crossed"
    assert relations[("patient", "donor")] == "identical"


def test_integration_effects_name_only_what_a_column_would_erase() -> None:
    design = _design()

    # Only columns whose integration would erase another column's contrast are listed.
    assert design.integration_effects(_obs(), ["sample", "patient", "tissue", "donor"]) == [
        "integrating over `sample` would also remove differences between `patient`, `tissue`, "
        "`donor` groups",
    ]
