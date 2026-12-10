"""Shared text and prefix-matching helpers for resource managers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from ..i18n import _

T = TypeVar("T")
E = TypeVar("E", bound=Exception)


def require_text(value: str, name: str, error: type[E]) -> str:
    """Return *value* stripped, raising *error* if it is empty."""
    if not (cleaned := value.strip()):
        raise error(_("{name} cannot be empty.", name=name))
    return cleaned


def resolve_unique_match(
    matches: Sequence[tuple[str, T]],
    prefix: str,
    *,
    label: str,
    error: type[E],
) -> tuple[str, T]:
    """Return the only match for *prefix* or raise the matching domain error."""
    cleaned = prefix.strip()
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise error(_("{label} not found: {prefix}", label=label, prefix=cleaned))
    for item in matches:
        if item[0] == cleaned:
            return item
    raise error(_("Ambiguous prefix: {name} -> {matches}", name=cleaned, matches=", ".join(m[0] for m in matches)))


def resolve_from_matches(
    find_matches: Callable[[str], Sequence[tuple[str, T]]],
    prefix: str,
    *,
    label: str,
    error: type[E],
) -> tuple[str, T]:
    """Resolve *prefix* via *find_matches*, translating ValueError into *error*."""
    try:
        matches = find_matches(prefix)
    except ValueError as exc:
        raise error(str(exc)) from exc
    return resolve_unique_match(matches, prefix, label=label, error=error)
