"""Centered empty-state welcome banner shown before the first chat turn."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.markup import escape
from textual.widgets import Static

from ....i18n import _
from ..theme import BORDER_DEFAULT, FG_MUTED, FG_PRIMARY, FG_SECONDARY
from .header import BRAND_MARKUP, format_rag_badge, get_session_metadata

if TYPE_CHECKING:
    from ..repl import OllamaREPL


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

    def __init__(self, repl: OllamaREPL, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.repl = repl

    def on_mount(self) -> None:
        self.update_welcome()

    def update_welcome(self) -> None:
        model_name, effort, rag_db = get_session_metadata(self.repl)

        meta_parts = [
            f"[bold {FG_PRIMARY}]{escape(model_name)}[/bold {FG_PRIMARY}]",
            f"[{FG_SECONDARY}]{escape(effort)}[/{FG_SECONDARY}]",
        ]
        if rag_badge := format_rag_badge(rag_db):
            meta_parts.append(rag_badge)
        meta_parts.append(f"[{FG_MUTED}]{escape(_format_cwd())}[/{FG_MUTED}]")
        meta_line = f"  [{BORDER_DEFAULT}]·[/]  ".join(meta_parts)

        hints = (
            f"[bold {FG_SECONDARY}]/[/bold {FG_SECONDARY}] [{FG_MUTED}]{escape(_('commands'))}[/{FG_MUTED}]"
            f"   [{BORDER_DEFAULT}]·[/]   "
            f"[bold {FG_SECONDARY}]@[/bold {FG_SECONDARY}] [{FG_MUTED}]{escape(_('files'))}[/{FG_MUTED}]"
            f"   [{BORDER_DEFAULT}]·[/]   "
            f"[bold {FG_SECONDARY}]tab[/bold {FG_SECONDARY}] [{FG_MUTED}]{escape(_('complete'))}[/{FG_MUTED}]"
            f"   [{BORDER_DEFAULT}]·[/]   "
            f"[bold {FG_SECONDARY}]\\+enter[/bold {FG_SECONDARY}] [{FG_MUTED}]{escape(_('newline'))}[/{FG_MUTED}]"
        )
        self.update(f"{BRAND_MARKUP}\n\n{meta_line}\n\n{hints}")
