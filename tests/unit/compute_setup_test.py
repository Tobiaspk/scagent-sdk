"""Compute setup: shipped definitions, per-environment lock hashes, plans, adoption, host config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scagent import resources
from scagent.errors import EnvironmentProfileError
from scagent.execution import host
from scagent.execution.build import (
    Machine,
    _is_built,
    _mark_built,
    plan,
    stale_folders,
)
from scagent.execution.lock import PixiLock
from scagent.home import BuiltRuntime, HostConfig

COMPUTE = resources.compute_dir()
GPU_HOST = Machine("linux-64", cuda=True)
CPU_HOST = Machine("linux-64", cuda=False)


def _built(tmp_path: Path, *names: str) -> dict[str, BuiltRuntime]:
    shipped = host.lock()
    built = {}
    for name in names:
        prefix = tmp_path / name
        (prefix / "bin").mkdir(parents=True)
        (prefix / "bin" / "python").write_text("", encoding="utf-8")
        built[name] = BuiltRuntime(
            name, prefix, shipped.entry_hash(name, "linux-64"), COMPUTE / "pixi.toml"
        )
    return built


# --- lock entries ----------------------------------------------------------------------------


def test_an_environment_hash_ignores_every_other_environment(tmp_path: Path) -> None:
    raw = yaml.safe_load((COMPUTE / "pixi.lock").read_text(encoding="utf-8"))
    original = PixiLock.read(COMPUTE / "pixi.lock")
    raw["environments"]["cellbender"]["packages"]["linux-64"].pop()
    changed_path = tmp_path / "pixi.lock"
    changed_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    changed = PixiLock.read(changed_path)

    assert changed.entry_hash("rapids", "linux-64") == original.entry_hash("rapids", "linux-64")
    assert changed.entry_hash("cellbender", "linux-64") != original.entry_hash(
        "cellbender", "linux-64"
    )


def test_a_platform_without_packages_has_no_entry() -> None:
    lock = host.lock()
    with pytest.raises(EnvironmentProfileError, match="no 'rapids' environment for osx-arm64"):
        lock.entry_hash("rapids", "osx-arm64")


# --- definitions resolved against a machine ---------------------------------------------------


def test_every_environment_a_skill_names_is_defined() -> None:
    from scagent.capabilities.registry import CapabilityRegistry

    used = {
        tool.environment
        for package in CapabilityRegistry(resources.skills_root()).discover()
        for tool in package.manifest.tools
    } - {"current"}
    assert used <= set(host.definitions().capabilities)


def test_every_runtime_is_in_the_lock() -> None:
    lock = host.lock()
    for name in host.definitions().runtimes:
        assert lock.platforms(name), name


def test_a_gpu_machine_runs_single_cell_steps_on_rapids(tmp_path: Path) -> None:
    registry = host.definitions().registry(
        _built(tmp_path, "rapids", "cellbender"), environment={"SITE": "x"}
    )
    profile = registry.resolve("gpu-singlecell")

    assert profile.runtime.name == "rapids"
    assert profile.gpu_preferred
    assert "rapids_singlecell" in profile.required_modules
    assert profile.environment["SITE"] == "x"
    assert registry.resolve("cellbender").gpu_required


def test_a_cpu_machine_runs_single_cell_steps_without_gpu_modules(tmp_path: Path) -> None:
    registry = host.definitions().registry(_built(tmp_path, "cpu"))
    profile = registry.resolve("gpu-singlecell")

    assert profile.runtime.name == "cpu"
    assert not profile.gpu_preferred and not profile.uses_gpu
    assert "rapids_singlecell" not in profile.required_modules
    assert registry.resolve("scvi").gpu_count == 0
    with pytest.raises(EnvironmentProfileError, match="with CUDA"):
        registry.resolve("cellbender")


def test_a_capability_without_a_built_runtime_says_how_to_get_it(tmp_path: Path) -> None:
    registry = host.definitions().registry(_built(tmp_path, "diffxpy"))

    with pytest.raises(EnvironmentProfileError, match="scagent setup"):
        registry.resolve("gpu-singlecell")
    assert registry.resolve("diffxpy").runtime.name == "diffxpy"


def test_a_runtime_from_another_release_is_noted(tmp_path: Path) -> None:
    built = _built(tmp_path, "rapids")
    registry = host.definitions().registry(built, current_hashes={"rapids": "0" * 16})

    assert "another scagent release" in registry.notes["gpu-singlecell"]
    assert host.definitions().registry(built).notes == {}


# --- plans --------------------------------------------------------------------------------------


def test_a_cuda_machine_builds_every_runtime(tmp_path: Path) -> None:
    planned = plan(host.definitions(), host.lock(), GPU_HOST, tmp_path)

    assert {runtime.name for runtime in planned.runtimes} == {"rapids", "cellbender", "diffxpy"}
    assert planned.skipped == {}
    assert all(runtime.state == "build" for runtime in planned.runtimes)
    assert all(runtime.folder.parent == tmp_path for runtime in planned.runtimes)


def test_without_cuda_single_cell_steps_get_the_cpu_runtime(tmp_path: Path) -> None:
    planned = plan(host.definitions(), host.lock(), CPU_HOST, tmp_path)

    assert {runtime.name for runtime in planned.runtimes} == {"cpu", "diffxpy"}
    assert "needs CUDA" in planned.skipped["cellbender"]
    assert set(planned.skipped) == {"cellbender"}


def test_a_mac_gets_the_cpu_runtime_and_is_told_what_it_cannot_run(tmp_path: Path) -> None:
    planned = plan(host.definitions(), host.lock(), Machine("osx-arm64", cuda=False), tmp_path)

    assert [runtime.name for runtime in planned.runtimes] == ["cpu"]
    assert "not available for osx-arm64" in planned.skipped["diffxpy"]


def test_a_gpu_machine_does_not_also_build_the_cpu_runtime(tmp_path: Path) -> None:
    planned = plan(host.definitions(), host.lock(), GPU_HOST, tmp_path)

    assert "cpu" not in {runtime.name for runtime in planned.runtimes}


def test_named_lock_platforms_install_on_their_subdir() -> None:
    lock = host.lock()

    assert lock.platforms("rapids") == ("linux-64",)
    assert set(lock.platforms("cpu")) == {"linux-64", "linux-aarch64", "osx-arm64"}


def test_a_built_runtime_is_not_rebuilt(tmp_path: Path) -> None:
    first = plan(host.definitions(), host.lock(), GPU_HOST, tmp_path)
    diffxpy = next(runtime for runtime in first.runtimes if runtime.name == "diffxpy")
    (diffxpy.prefix / "bin").mkdir(parents=True)
    (diffxpy.prefix / "bin" / "python").write_text("", encoding="utf-8")
    _mark_built(diffxpy, "built", "pixi test")

    again = plan(host.definitions(), host.lock(), GPU_HOST, tmp_path)
    states = {runtime.name: runtime.state for runtime in again.runtimes}

    assert states["diffxpy"] == "ready"
    assert states["rapids"] == "build"
    assert not _is_built(diffxpy.folder, "diffxpy", "0" * 16)


# --- setup with a site's shared runtimes -----------------------------------------------------


def _shared_site(tmp_path: Path) -> Path:
    """A site whose envs_dir already holds every runtime a CUDA machine needs, built."""

    envs = tmp_path / "shared-envs"
    for runtime in plan(host.definitions(), host.lock(), GPU_HOST, envs).runtimes:
        (runtime.prefix / "bin").mkdir(parents=True)
        (runtime.prefix / "bin" / "python").write_text("", encoding="utf-8")
        _mark_built(runtime, "built", "pixi test")
    site = tmp_path / "lab.toml"
    site.write_text(
        f'envs_dir = "{envs}"\n\n[environment]\nCELLTYPIST_FOLDER = "/shared/celltypist"\n',
        encoding="utf-8",
    )
    return site


def _setup(monkeypatch: pytest.MonkeyPatch, home: Path, **options: object) -> list[str]:
    from scagent import setup

    monkeypatch.setenv("SCAGENT_HOME", str(home))
    monkeypatch.setattr(setup, "find_pixi", lambda explicit=None: None)
    monkeypatch.setattr(setup, "detect_machine", lambda pixi: GPU_HOST)
    monkeypatch.setattr(setup, "_check", lambda config, say: 0)
    said: list[str] = []
    assert setup.run(setup.SetupOptions(**options), said.append) == 0  # type: ignore[arg-type]
    return said


def test_a_site_with_shared_runtimes_needs_no_build_and_no_pixi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = _shared_site(tmp_path)

    said = _setup(monkeypatch, tmp_path / "home", site=str(site))

    config = HostConfig.load(tmp_path / "home" / "config.toml")
    assert config is not None
    assert config.envs_dir == tmp_path / "shared-envs"
    assert set(config.runtimes) == {"rapids", "cellbender", "diffxpy"}
    assert all(r.prefix.is_relative_to(tmp_path / "shared-envs") for r in config.runtimes.values())
    assert config.environment["CELLTYPIST_FOLDER"] == "/shared/celltypist"
    assert any("already built" in line for line in said)


def test_an_explicit_envs_dir_wins_over_the_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scagent import setup

    site = _shared_site(tmp_path)
    monkeypatch.setenv("SCAGENT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(setup, "find_pixi", lambda explicit=None: None)
    monkeypatch.setattr(setup, "detect_machine", lambda pixi: GPU_HOST)

    with pytest.raises(EnvironmentProfileError, match="must be built here.*pixi.sh"):
        setup.run(setup.SetupOptions(site=str(site), envs_dir=tmp_path / "mine"), lambda _: None)


# --- host configuration --------------------------------------------------------------------------


def test_host_config_round_trips(tmp_path: Path) -> None:
    config = HostConfig(
        runtimes={
            "rapids": BuiltRuntime(
                "rapids", tmp_path / 'odd "dir"', "a" * 16, tmp_path / "rapids" / "pixi.toml"
            )
        },
        environment={"SCIMILARITY_MODEL_PATH": "/models/human"},
        envs_dir=tmp_path / "envs",
    )
    path = config.write(tmp_path / "config.toml")
    loaded = HostConfig.load(path)

    assert loaded is not None
    assert loaded.runtimes == config.runtimes
    assert loaded.environment == config.environment
    assert loaded.envs_dir == config.envs_dir
    assert loaded.written_at


def test_no_config_means_setup_has_not_run(tmp_path: Path) -> None:
    assert HostConfig.load(tmp_path / "config.toml") is None


def test_a_runtime_built_in_a_shared_folder_is_readable_by_the_group(tmp_path: Path) -> None:
    from scagent.execution.build import share_with_group

    shared = tmp_path / "shared"
    shared.mkdir(mode=0o2775)
    shared.chmod(0o2775)
    runtime = shared / "rapids-0000000000000000"
    (runtime / "conda-meta").mkdir(parents=True)
    record = runtime / "conda-meta" / "zlib.json"
    record.write_text("{}", encoding="utf-8")
    record.chmod(0o600)
    tool = runtime / "python"
    tool.write_text("", encoding="utf-8")
    tool.chmod(0o700)
    (runtime / "link").symlink_to(tool)

    share_with_group(runtime)

    assert record.stat().st_mode & 0o777 == 0o640
    assert tool.stat().st_mode & 0o777 == 0o750


def test_a_private_folder_stays_private(tmp_path: Path) -> None:
    from scagent.execution.build import share_with_group

    private = tmp_path / "private"
    private.mkdir()
    private.chmod(0o700)
    record = private / "rapids-0000000000000000" / "record.json"
    record.parent.mkdir()
    record.write_text("{}", encoding="utf-8")
    record.chmod(0o600)

    share_with_group(record.parent)

    assert record.stat().st_mode & 0o777 == 0o600


def test_unused_runtime_folders_are_found_for_pruning(tmp_path: Path) -> None:
    keep = tmp_path / f"rapids-{'a' * 16}"
    old = tmp_path / f"rapids-{'b' * 16}"
    other = tmp_path / "cache"
    for folder in (keep, old, other):
        folder.mkdir()

    assert stale_folders(tmp_path, {keep}) == [old]


def test_doctor_without_setup_says_to_run_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scagent.cli import main

    monkeypatch.setenv("SCAGENT_HOME", str(tmp_path))
    monkeypatch.delenv("SCAGENT_ENVIRONMENTS_FILE", raising=False)

    assert main(["doctor", "environment"]) == 2
    assert "run scagent setup" in capsys.readouterr().err
