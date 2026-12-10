from __future__ import annotations

import unittest

import pytest

from ollama_agent.core.resource_manager import (
    require_text,
    resolve_from_matches,
    resolve_unique_match,
)


class ItemDomainError(RuntimeError):
    pass


class TestResourceManagerHelpers(unittest.TestCase):
    """Unit tests for require_text, resolve_unique_match, and resolve_from_matches."""

    def test_require_text_valid(self) -> None:
        assert require_text("  hello world  ", "Field", ValueError) == "hello world"

    def test_require_text_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="Name cannot be empty"):
            require_text("   ", "Name", ValueError)

    def test_resolve_unique_match_success(self) -> None:
        match = resolve_unique_match(
            [("id1", "val1")],
            "id1",
            label="Item",
            error=ItemDomainError,
        )
        assert match == ("id1", "val1")

    def test_resolve_unique_match_not_found_raises(self) -> None:
        with pytest.raises(ItemDomainError, match="Item not found: missing"):
            resolve_unique_match(
                [],
                "missing",
                label="Item",
                error=ItemDomainError,
            )

    def test_resolve_unique_match_ambiguous_raises(self) -> None:
        with pytest.raises(ItemDomainError, match="Ambiguous prefix: id -> id1, id2"):
            resolve_unique_match(
                [("id1", "v1"), ("id2", "v2")],
                "id",
                label="Item",
                error=ItemDomainError,
            )

    def test_resolve_unique_match_exact_match_takes_precedence(self) -> None:
        match = resolve_unique_match(
            [("test", "v1"), ("test-all", "v2")],
            "test",
            label="Item",
            error=ItemDomainError,
        )
        assert match == ("test", "v1")

    def test_resolve_unique_match_strips_prefix_whitespace(self) -> None:
        match = resolve_unique_match(
            [("test", "v1"), ("test-all", "v2")],
            "  test  ",
            label="Item",
            error=ItemDomainError,
        )
        assert match == ("test", "v1")

        with pytest.raises(ItemDomainError, match=r"Item not found: missing$"):
            resolve_unique_match([], "  missing  ", label="Item", error=ItemDomainError)

        with pytest.raises(ItemDomainError, match="Ambiguous prefix: id -> id1, id2"):
            resolve_unique_match([("id1", "v1"), ("id2", "v2")], "  id  ", label="Item", error=ItemDomainError)

    def test_resolve_from_matches_success_and_errors(self) -> None:
        items = {"tool-a": "alpha", "tool-b": "beta"}

        def finder(prefix: str) -> list[tuple[str, str]]:
            if prefix == "invalid!":
                raise ValueError("Invalid prefix")
            return [(k, v) for k, v in items.items() if k.startswith(prefix)]

        assert resolve_from_matches(finder, "tool-a", label="Item", error=ItemDomainError) == ("tool-a", "alpha")

        with pytest.raises(ItemDomainError, match="Item not found: missing"):
            resolve_from_matches(finder, "missing", label="Item", error=ItemDomainError)

        with pytest.raises(ItemDomainError, match="Ambiguous prefix"):
            resolve_from_matches(finder, "tool", label="Item", error=ItemDomainError)

        with pytest.raises(ItemDomainError, match="Invalid prefix") as exc_info:
            resolve_from_matches(finder, "invalid!", label="Item", error=ItemDomainError)
        assert isinstance(exc_info.value.__cause__, ValueError)


if __name__ == "__main__":
    unittest.main()
