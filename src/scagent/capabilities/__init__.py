"""Executable skill discovery, validation, and execution.

Names load on first use, so importing one submodule (the broker needs only the manifest types)
does not pull in the executor, which itself depends on the broker.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CapabilityContext": "results",
    "CapabilityExecutor": "executor",
    "CapabilityManifest": "manifest",
    "CapabilityReadiness": "manifest",
    "CapabilityRegistry": "registry",
    "CapabilityResult": "results",
    "CapabilityTool": "manifest",
    "ModelMedia": "results",
    "ReadinessReport": "readiness",
    "SkillPackage": "registry",
    "probe_packages": "readiness",
    "render_readiness_block": "readiness",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
