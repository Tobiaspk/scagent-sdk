from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scagent.cli import main

COUNTS = "aaaaaaaa-0000-0000-0000-000000000001"
NORMALIZE = "bbbbbbbb-0000-0000-0000-000000000002"
PLOT = "cccccccc-0000-0000-0000-000000000003"
UNRELATED = "dddddddd-0000-0000-0000-000000000004"


def _step(step_id: str, tool: str, revision: int, files: list[str], **extra: Any) -> dict[str, Any]:
    return {
        "tool_name": tool,
        "skill_id": "skill",
        "skill_version": "1.0",
        "summary": f"{tool} ran",
        "path": f"artifacts/capabilities/{tool}--{step_id}",
        "files": [{"relative_path": name} for name in files],
        "input_state_revision": revision,
        "environment": {"name": "cpu", "module_versions": {"scanpy": "1.12"}},
        **extra,
    }


def _session(root: Path) -> Path:
    counts = f"artifacts/capabilities/count--{COUNTS}/counts.zarr"
    normalized = f"artifacts/capabilities/normalize--{NORMALIZE}/normalized.zarr"
    artifacts = {
        COUNTS: _step(COUNTS, "count", 1, ["counts.zarr"], arguments={"path": "/data/raw.h5ad"}),
        NORMALIZE: _step(
            NORMALIZE,
            "normalize",
            2,
            ["normalized.zarr"],
            arguments={},
            # Recorded at the session's original location, as in a copied session.
            lineage={"requested_input": f"/old/place/{counts}"},
        ),
        PLOT: _step(
            PLOT,
            "plot",
            4,
            ["analysis.py", "plot.png"],
            arguments={"code": f'ad.read_zarr(session_dir / "{normalized}")'},
        ),
        UNRELATED: _step(UNRELATED, "unrelated", 3, ["other.csv"], arguments={}),
    }
    (root / "state.json").write_text(json.dumps({"artifacts": artifacts}))
    details = {"target_sum": 10000, "matrix_id": "sha256:x", "sizes": list(range(100))}
    result = root / f"artifacts/capabilities/normalize--{NORMALIZE}/result.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"details": details}))
    return root


def test_lineage_walks_recorded_inferred_and_external_links(tmp_path: Path, capsys) -> None:
    session = _session(tmp_path)
    target = session / f"artifacts/capabilities/plot--{PLOT}/plot.png"

    assert main(["session", "lineage", str(target)]) == 0
    out = capsys.readouterr().out

    steps = [line for line in out.splitlines() if line[:1].isdigit()]
    assert steps == ["1. count [aaaaaaaa]", "2. normalize [bbbbbbbb]", "3. plot [cccccccc]"]
    assert "   in: /data/raw.h5ad (external)" in out
    assert "   in: counts.zarr@aaaaaaaa\n" in out
    assert "   in: normalized.zarr@bbbbbbbb (inferred from code)" in out
    assert "   params: target_sum=10000\n" in out
    assert f"   code: artifacts/capabilities/plot--{PLOT}/analysis.py" in out
    assert "- cpu: scanpy 1.12" in out


def test_lineage_resolves_outputs_view_names_and_rejects_unknown(tmp_path: Path, capsys) -> None:
    session = _session(tmp_path)
    figure = "figures/plot-png--plot--cccccccc.png"

    assert main(["session", "lineage", figure, "--session", str(session)]) == 0
    assert "3. plot [cccccccc]" in capsys.readouterr().out

    assert main(["session", "lineage", "figures/nothing.png", "--session", str(session)]) == 2
    assert "cannot map" in capsys.readouterr().err
