"""GPU-preferred capabilities: backend selection, worker environment, and CPU fallback."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import scagent_sdk.capabilities  # noqa: F401 - import before execution (package import cycle)
from scagent_sdk.errors import EnvironmentProfileError
from scagent_sdk.execution import (
    EnvironmentBroker,
    EnvironmentProfile,
    EnvironmentRegistry,
    ExecutionRuntime,
)

SKILLS_ROOT = Path(__file__).parents[2] / ".claude" / "skills"
BACKEND_SCRIPTS = (
    "expression-preprocessing/scripts/preprocess.py",
    "dimensionality-reduction/scripts/reduce.py",
    "single-cell-clustering/scripts/clustering.py",
    "doublet-evidence/scripts/doublets.py",
)


def _runtime() -> ExecutionRuntime:
    return ExecutionRuntime(name="test-runtime", python=Path(sys.executable), gpu_probe="torch")


def _profile(name: str = "science", **kwargs: Any) -> EnvironmentProfile:
    return EnvironmentProfile(name=name, runtime=_runtime(), **kwargs)


def _probe(devices: int, free_mb: list[int] | None = None) -> dict[str, Any]:
    return {
        "gpu_devices": devices,
        "gpu_memory": [
            {"device": index, "free_mb": free, "total_mb": 81000}
            for index, free in enumerate(free_mb or [])
        ],
        "gpu_error": None if devices else "cudaErrorInsufficientDriver",
    }


def test_registry_reads_gpu_preferred_and_keeps_unchanged_fingerprints(tmp_path: Path) -> None:
    config = tmp_path / "environments.toml"
    config.write_text(
        f"""schema_version = 2
[runtimes.shared]
python = "{sys.executable}"

[capabilities.preferred]
runtime = "shared"
gpu_preferred = true
min_gpu_memory_mb = 4096

[capabilities.required]
runtime = "shared"
gpu_required = true
""",
        encoding="utf-8",
    )
    registry = EnvironmentRegistry.from_path(config)
    preferred = registry.resolve("preferred")
    required = registry.resolve("required")

    assert preferred.gpu_preferred and not preferred.gpu_required
    assert preferred.gpu_count == 1 and preferred.uses_gpu
    # Opting in changes only the opted-in profile's fingerprint.
    assert required.fingerprint == EnvironmentProfile(
        name="required", runtime=required.runtime, gpu_required=True, gpu_count=1
    ).fingerprint
    assert preferred.fingerprint != EnvironmentProfile(
        name="preferred", runtime=preferred.runtime, gpu_count=1, min_gpu_memory_mb=4096
    ).fingerprint


def test_gpu_required_and_preferred_are_mutually_exclusive() -> None:
    with pytest.raises(EnvironmentProfileError, match="mutually exclusive"):
        _profile(gpu_required=True, gpu_preferred=True, gpu_count=1).validate()
    with pytest.raises(EnvironmentProfileError, match="gpu_count"):
        _profile(gpu_preferred=True, gpu_count=0).validate()


@pytest.mark.parametrize(
    ("profile_kwargs", "probe", "backend", "reason"),
    [
        ({"gpu_required": True, "gpu_count": 1}, _probe(1, [40000]), "gpu", None),
        ({"gpu_preferred": True, "gpu_count": 1}, _probe(1, [40000]), "gpu", None),
        ({"gpu_preferred": True, "gpu_count": 1}, _probe(0), "cpu", "requires 1 GPU(s)"),
        (
            {"gpu_preferred": True, "gpu_count": 1, "min_gpu_memory_mb": 8192},
            _probe(1, [2048]),
            "cpu",
            "8192 MiB free",
        ),
        ({}, _probe(1, [40000]), "cpu", None),
    ],
)
def test_select_backend(
    profile_kwargs: dict[str, Any], probe: dict[str, Any], backend: str, reason: str | None
) -> None:
    selected, why = EnvironmentBroker.select_backend(_profile(**profile_kwargs), probe)

    assert selected == backend
    if reason is None:
        assert why is None
    else:
        assert why is not None and reason in why


def test_only_gpu_required_profiles_fail_validation_without_a_gpu() -> None:
    from scagent_sdk.errors import CapabilityExecutionError

    no_gpu = {"module_errors": {}, **_probe(0)}
    EnvironmentBroker._validate_profile(_profile(gpu_preferred=True, gpu_count=1), no_gpu)
    with pytest.raises(CapabilityExecutionError, match="requires 1 GPU"):
        EnvironmentBroker._validate_profile(_profile(gpu_required=True, gpu_count=1), no_gpu)


def test_probe_all_reports_a_gpu_only_capability_and_keeps_probing() -> None:
    # The control-plane interpreter has no usable CUDA torch, like a CPU-only node.
    registry = EnvironmentRegistry(
        {
            "gpu-only": _profile("gpu-only", gpu_required=True, gpu_count=1),
            "preferred": _profile("preferred", gpu_preferred=True, gpu_count=1),
        }
    )

    results = {item["name"]: item for item in EnvironmentBroker(registry).probe_all()}

    assert results["gpu-only"]["available"] is False
    assert "requires 1 GPU" in results["gpu-only"]["error"]
    assert results["preferred"]["available"] is True
    assert results["preferred"]["compute_backend"] == "cpu"


def _environment_echo(tmp_path: Path, profile: EnvironmentProfile, probe: dict[str, Any]) -> Any:
    """Execute a worker that returns its own environment, with the probe result pre-seeded."""

    root = tmp_path / "skill"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "echo.py").write_text(
        "import os\n\n"
        "def run(arguments, context):\n"
        "    names = ('SCAGENT_COMPUTE_BACKEND', 'CUDA_VISIBLE_DEVICES', 'NUMBA_NUM_THREADS')\n"
        "    return {name: os.environ.get(name) for name in names}\n",
        encoding="utf-8",
    )
    staging = tmp_path / "staging"
    staging.mkdir()
    broker = EnvironmentBroker(EnvironmentRegistry({profile.name: profile}))
    broker._healthy.add(profile.name)
    broker._probe_results[profile.name] = probe
    tool = SimpleNamespace(
        environment=profile.name,
        entrypoint_parts=(Path("scripts/echo.py"), "run"),
        name="echo",
    )
    context = SimpleNamespace(
        scientific_session_id="session",
        session_dir=tmp_path,
        staging_dir=staging,
        skill_id="echo",
        tool_name="echo",
        execution_id="execution",
        state_revision=0,
        state_facts={},
        state_lineage={},
        artifact_relative_path="",
        state_decisions={},
        skill_version="1",
    )
    return broker.execute(SimpleNamespace(root=root), tool, {}, context)  # type: ignore[arg-type]


def test_cpu_fallback_hides_the_gpu_and_bounds_threads(tmp_path: Path) -> None:
    profile = _profile(gpu_preferred=True, gpu_count=1, min_gpu_memory_mb=4096)

    execution = _environment_echo(tmp_path, profile, _probe(0))

    assert execution.value["SCAGENT_COMPUTE_BACKEND"] == "cpu"
    assert execution.value["CUDA_VISIBLE_DEVICES"] == ""
    assert int(execution.value["NUMBA_NUM_THREADS"]) >= 1
    assert execution.provenance["compute_backend"] == "cpu"
    assert "requires 1 GPU" in execution.provenance["cpu_fallback_reason"]


def test_usable_gpu_is_selected_and_pinned(tmp_path: Path) -> None:
    profile = _profile(gpu_preferred=True, gpu_count=1, min_gpu_memory_mb=4096)

    execution = _environment_echo(tmp_path, profile, _probe(2, [1024, 60000]))

    assert execution.value["SCAGENT_COMPUTE_BACKEND"] == "gpu"
    assert execution.value["CUDA_VISIBLE_DEVICES"] == "1"
    assert execution.provenance["compute_backend"] == "gpu"
    assert execution.provenance["cpu_fallback_reason"] is None


def test_cpu_thread_environment_uses_the_allocation_size() -> None:
    assert EnvironmentBroker.cpu_thread_environment(4) == {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMBA_NUM_THREADS": "4",
    }


def _load_script(relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"backend_{Path(relative).stem}", SKILLS_ROOT / relative
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_modules(
    monkeypatch: pytest.MonkeyPatch, device_count: int | Exception
) -> tuple[Any, Any]:
    rsc = ModuleType("rapids_singlecell")
    scanpy = ModuleType("scanpy")

    def count() -> int:
        if isinstance(device_count, Exception):
            raise device_count
        return device_count

    cupy = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=count)))
    monkeypatch.setitem(sys.modules, "rapids_singlecell", rsc)
    monkeypatch.setitem(sys.modules, "scanpy", scanpy)
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    return rsc, scanpy


@pytest.mark.parametrize("relative", BACKEND_SCRIPTS)
def test_scripts_follow_the_broker_backend_choice(
    relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script(relative)
    rsc, scanpy = _fake_modules(monkeypatch, device_count=1)

    monkeypatch.setenv("SCAGENT_COMPUTE_BACKEND", "cpu")
    assert module._single_cell_backend() == (scanpy, "scanpy")
    monkeypatch.setenv("SCAGENT_COMPUTE_BACKEND", "gpu")
    assert module._single_cell_backend() == (rsc, "rapids_singlecell")


@pytest.mark.parametrize("relative", BACKEND_SCRIPTS)
def test_scripts_detect_the_device_outside_the_broker(
    relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script(relative)
    monkeypatch.delenv("SCAGENT_COMPUTE_BACKEND", raising=False)

    rsc, _ = _fake_modules(monkeypatch, device_count=1)
    assert module._single_cell_backend() == (rsc, "rapids_singlecell")
    _, scanpy = _fake_modules(monkeypatch, device_count=RuntimeError("no CUDA driver"))
    assert module._single_cell_backend() == (scanpy, "scanpy")


@pytest.mark.parametrize("relative", BACKEND_SCRIPTS[:3])
def test_device_transfers_are_skipped_on_cpu(
    relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script(relative)
    # Any attempt to import rapids_singlecell.get would fail: the CPU path must not touch it.
    monkeypatch.setitem(sys.modules, "rapids_singlecell", None)

    module._to_gpu(object(), "scanpy")
    module._to_cpu(object(), "scanpy")


def _fake_cupy_environment(tmp_path: Path) -> dict[str, str]:
    """A worker environment whose ``cupy`` reports one GPU with 40 GiB free."""

    package = tmp_path / "fake" / "cupy"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import contextlib\n"
        "from types import SimpleNamespace\n"
        "runtime = SimpleNamespace(\n"
        "    getDeviceCount=lambda: 1,\n"
        "    runtimeGetVersion=lambda: 13010,\n"
        "    memGetInfo=lambda: (40 * 1024**3, 80 * 1024**3),\n"
        ")\n"
        "cuda = SimpleNamespace(runtime=runtime, Device=lambda index: contextlib.nullcontext())\n",
        encoding="utf-8",
    )
    return {"PYTHONPATH": str(tmp_path / "fake")}


def test_probe_runs_the_gpu_check_and_reports_its_failure(tmp_path: Path) -> None:
    runtime = ExecutionRuntime(name="test-runtime", python=Path(sys.executable))
    broker = EnvironmentBroker(EnvironmentRegistry({}))
    environment = _fake_cupy_environment(tmp_path)

    failing = broker._run_probe(
        runtime,
        modules=("cupy",),
        measure_gpu=True,
        environment=environment,
        gpu_check="raise RuntimeError('kernel launch failed: named symbol not found')",
    )
    passing = broker._run_probe(
        runtime, modules=("cupy",), measure_gpu=True, environment=environment, gpu_check="x = 1"
    )

    assert failing["gpu_devices"] == 1
    assert "named symbol not found" in failing["gpu_check_error"]
    assert passing["gpu_check_error"] is None


def test_failed_gpu_check_only_moves_capabilities_that_declare_it_to_cpu() -> None:
    result = {**_probe(1, [40000]), "gpu_check_error": "RuntimeError: named symbol not found"}
    checked = _profile(gpu_preferred=True, gpu_count=1, gpu_check="import kernels")
    unchecked = _profile(gpu_preferred=True, gpu_count=1)

    backend, reason = EnvironmentBroker.select_backend(checked, result)
    assert backend == "cpu"
    assert reason is not None and "check failed on this GPU" in reason
    # scVI shares the runtime but uses torch, which works on this GPU.
    assert EnvironmentBroker.select_backend(unchecked, result) == ("gpu", None)


def test_registry_reads_capability_gpu_check(tmp_path: Path) -> None:
    config = tmp_path / "environments.toml"
    config.write_text(
        f'''schema_version = 2
[runtimes.shared]
python = "{sys.executable}"

[capabilities.checked]
runtime = "shared"
gpu_preferred = true
gpu_check = """
import json
"""
''',
        encoding="utf-8",
    )
    profile = EnvironmentRegistry.from_path(config).resolve("checked")

    assert profile.gpu_check.strip() == "import json"
    assert profile.fingerprint != replace(profile, gpu_check="").fingerprint
