"""How a dataset's grouping columns relate, reported as facts.

Which obs column is the capture library, which is a technical batch, and which carries the biology
of interest is an experimental-design question the metadata alone cannot answer. What the metadata
can show is how the candidate columns group the cells, and therefore what correcting over one of
them would also remove: if every ``sample`` has a single ``condition``, integrating over ``sample``
also removes the condition differences. These functions report exactly that and never assign roles.
"""

from __future__ import annotations

from typing import Any

MAX_DESIGN_LEVELS = 200


def design_columns(obs: Any) -> list[str]:
    """Columns that could group cells by design: 2..200 levels, no float or boolean measurements."""

    import pandas as pd

    columns = []
    n_obs = len(obs)
    for name in obs.columns:
        series = obs[name]
        if pd.api.types.is_float_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        n_unique = int(series.dropna().nunique())
        if 2 <= n_unique <= MAX_DESIGN_LEVELS and n_unique < 0.5 * n_obs:
            columns.append(str(name))
    return columns


def _determines(obs: Any, a: str, b: str) -> bool:
    """True when every level of ``a`` has a single level of ``b``."""

    frame = obs[[a, b]].dropna().astype(str)
    return bool((frame.groupby(a, observed=True)[b].nunique() <= 1).all())


def column_relations(obs: Any, columns: list[str]) -> list[dict[str, str]]:
    """How each pair of design columns groups cells: identical, nested, or crossed."""

    relations = []
    for i, a in enumerate(columns):
        for b in columns[i + 1 :]:
            a_b, b_a = _determines(obs, a, b), _determines(obs, b, a)
            if a_b and b_a:
                relation, text = "identical", f"`{a}` and `{b}` group the cells identically"
            elif a_b:
                relation = "nested"
                text = f"each `{a}` has a single `{b}` (`{a}` is nested in `{b}`)"
            elif b_a:
                relation = "nested"
                text = f"each `{b}` has a single `{a}` (`{b}` is nested in `{a}`)"
            else:
                relation, text = "crossed", f"`{a}` and `{b}` are crossed"
            relations.append({"a": a, "b": b, "relation": relation, "text": text})
    return relations


def integration_effects(obs: Any, columns: list[str]) -> list[str]:
    """For each column, the other design columns that integrating over it would also erase.

    Integrating over a column removes differences between groups of any column that is constant
    within each of its levels. Only columns where that happens are listed; identical groupings are
    skipped, because they are the same column.
    """

    lines = []
    for batch in columns:
        lost = [
            other
            for other in columns
            if other != batch
            and _determines(obs, batch, other)
            and not _determines(obs, other, batch)
        ]
        if lost:
            names = ", ".join(f"`{name}`" for name in lost)
            lines.append(
                f"integrating over `{batch}` would also remove differences between {names} groups"
            )
    return lines
