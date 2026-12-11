"""Where the files scagent ships with live: inside an installed wheel, or in a checkout.

A wheel carries the skills and the compute definitions inside the package (see hatch_build.py).
An editable install reads the same files from the repository it was installed from.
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


def compute_dir() -> Path:
    """The compute definitions: pixi.toml, pixi.lock, environments.toml, and site settings."""

    return _shipped(_PACKAGE / "compute", _CHECKOUT / "compute")


def checkout_root() -> Path | None:
    """The repository this scagent runs from, when it is an editable checkout."""

    return None if (_PACKAGE / "skills").exists() else _CHECKOUT
