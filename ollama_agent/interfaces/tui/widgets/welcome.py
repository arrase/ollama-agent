"""Centered empty-state welcome banner shown before the first chat turn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.markup import escape
from textual.widgets import Static

from ....i18n import _
from ..theme import (
    ACCENT_SKY,
    ACCENT_VIOLET,
    BORDER_DEFAULT,
    FG_MUTED,
    FG_PRIMARY,
    FG_SECONDARY,
)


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

    def __init__(self, repl: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.repl = repl

    def on_mount(self) -> None:
        self.update_welcome()

    def update_welcome(self) -> None:
        ms = self.repl.runtime.settings.model
        rag_ctx = self.repl._rag_ctx
        rag_db = rag_ctx.rag_manager.current_database if rag_ctx else None

        meta_parts = [
            f"[bold {FG_PRIMARY}]{escape(ms.name)}[/bold {FG_PRIMARY}]",
            f"[{FG_SECONDARY}]{escape(ms.reasoning_effort)}[/{FG_SECONDARY}]",
        ]
        if rag_db:
            meta_parts.append(
                f"[{FG_SECONDARY}]{_('RAG:')}[/{FG_SECONDARY}] "
                f"[bold {ACCENT_VIOLET}]{escape(rag_db)}[/bold {ACCENT_VIOLET}]"
            )
        meta_parts.append(f"[{FG_MUTED}]{escape(_format_cwd())}[/{FG_MUTED}]")
        meta_line = f"  [{BORDER_DEFAULT}]·[/]  ".join(meta_parts)

        brand = f"[bold {ACCENT_SKY}]◆ ollama-agent[/bold {ACCENT_SKY}]"
        hints = (
            f"[bold {FG_SECONDARY}]/[/bold {FG_SECONDARY}] [{FG_MUTED}]{_('commands')}[/{FG_MUTED}]"
            f"   [{BORDER_DEFAULT}]·[/]   "
            f"[bold {FG_SECONDARY}]@[/bold {FG_SECONDARY}] [{FG_MUTED}]{_('files')}[/{FG_MUTED}]"
            f"   [{BORDER_DEFAULT}]·[/]   "
            f"[bold {FG_SECONDARY}]tab[/bold {FG_SECONDARY}] [{FG_MUTED}]{_('complete')}[/{FG_MUTED}]"
            f"   [{BORDER_DEFAULT}]·[/]   "
            f"[bold {FG_SECONDARY}]\\+enter[/bold {FG_SECONDARY}] [{FG_MUTED}]{_('newline')}[/{FG_MUTED}]"
        )
        self.update(f"{brand}\n\n{meta_line}\n\n{hints}")
