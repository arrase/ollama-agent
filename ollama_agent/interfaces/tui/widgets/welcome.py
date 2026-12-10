"""Centered empty-state welcome banner shown before the first chat turn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.content import Content
from textual.widgets import Static

from ....i18n import _
from ..protocols import REPLProtocol
from ..theme import BORDER_DEFAULT, FG_MUTED, FG_PRIMARY, FG_SECONDARY
from .header import BRAND_CONTENT, format_rag_badge, get_session_metadata


def _format_cwd() -> str:
    cwd = Path.cwd()
    home = Path.home()
    if cwd == home:
        return "~"
    if cwd.is_relative_to(home):
        return f"~/{cwd.relative_to(home)}"
    return str(cwd)


class WelcomeBanner(Static):
    """Centered empty-state banner displaying active session metadata and quick hints."""

    can_focus = False

    def __init__(self, repl: REPLProtocol, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.repl = repl

    def on_mount(self) -> None:
        self.update_welcome()

    def update_welcome(self) -> None:
        model_name, effort, rag_db = get_session_metadata(self.repl)

        meta_parts: list[Content] = [
            Content.styled(model_name, f"bold {FG_PRIMARY}"),
            Content.styled(effort, FG_SECONDARY),
        ]
        if rag_badge := format_rag_badge(rag_db):
            meta_parts.append(rag_badge)
        meta_parts.append(Content.styled(_format_cwd(), FG_MUTED))
        meta_line = Content.assemble("  ", ("·", BORDER_DEFAULT), "  ").join(meta_parts)

        hint_sep = Content.assemble("   ", ("·", BORDER_DEFAULT), "   ")
        hints = hint_sep.join(
            [
                Content.assemble(("/", f"bold {FG_SECONDARY}"), " ", (_("commands"), FG_MUTED)),
                Content.assemble(("@", f"bold {FG_SECONDARY}"), " ", (_("files"), FG_MUTED)),
                Content.assemble(("tab", f"bold {FG_SECONDARY}"), " ", (_("complete"), FG_MUTED)),
                Content.assemble(("\\+enter", f"bold {FG_SECONDARY}"), " ", (_("newline"), FG_MUTED)),
            ]
        )
        self.update(Content("\n\n").join([BRAND_CONTENT, meta_line, hints]))
