"""Where the files scagent ships with live: inside an installed wheel, or in a checkout.

A wheel carries the skills and the compute lock inside the package (see hatch_build.py). An editable
install reads the same files from the repository it was installed from.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

_PACKAGE = Path(str(files("scagent")))
_CHECKOUT = Path(__file__).resolve().parents[2]


def _shipped(packaged: Path, checkout: Path) -> Path:
    return packaged if packaged.exists() else checkout


def skills_root() -> Path:
    """The skills this scagent serves."""

    return _shipped(_PACKAGE / "skills", _CHECKOUT / "skills")


def compute_manifest() -> Path:
    """The Pixi manifest the compute environments are built from; pixi.lock sits beside it."""

    return _shipped(_PACKAGE / "compute" / "pixi.toml", _CHECKOUT / "pixi.toml")
