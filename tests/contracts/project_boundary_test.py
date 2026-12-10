"""This project never depends on the legacy cs_agent ``scagent`` package.

Both packages are named ``scagent``, so a name check cannot tell them apart. Instead every
``scagent`` import must resolve to a module in this repository, and nothing may point at the
legacy checkout.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).parents[2]
PACKAGE = REPO / "src" / "scagent"
LEGACY_CHECKOUT = "/cs_agent"


def _scagent_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(
                alias.name for alias in node.names if alias.name.split(".")[0] == "scagent"
            )
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            module = node.module or ""
            if module.split(".")[0] == "scagent":
                found.append(module)
    return found


def _resolves_here(module: str) -> bool:
    parts = module.split(".")[1:]
    base = PACKAGE.joinpath(*parts)
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def test_every_scagent_import_is_this_repository() -> None:
    sources = [*PACKAGE.rglob("*.py"), *(REPO / "tests").rglob("*.py")]
    unresolved = {
        str(path.relative_to(REPO)): missing
        for path in sources
        if (missing := [name for name in _scagent_imports(path) if not _resolves_here(name)])
    }

    assert unresolved == {}


def test_nothing_points_at_the_legacy_checkout() -> None:
    roots = [PACKAGE, REPO / "skills", REPO / "configs"]
    hits = [
        str(path.relative_to(REPO))
        for root in roots
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".toml", ".yaml", ".md"}
        and LEGACY_CHECKOUT in path.read_text(encoding="utf-8", errors="ignore")
    ]

    assert hits == []
