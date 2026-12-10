"""System widgets for prompt queue and command outputs."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import islice
from typing import Any

from rich.text import Text
from textual.content import Content
from textual.widgets import Static

from ....core import shorten
from ....i18n import _
from ..theme import ACCENT_SKY

_MAX_VISIBLE_QUEUED = 3


class PromptQueueWidget(Static):
    """Widget displaying currently queued prompts and commands."""

    can_focus = False

    def update_queue(self, queue: Sequence[str]) -> None:
        if not queue:
            self.display = False
            return

        self.display = True
        count = len(queue)
        lines: list[Content] = [
            Content.styled(f"⏳ {_('Queued ({count})', count=count)}", f"bold {ACCENT_SKY}"),
        ]

        for i, item in enumerate(islice(queue, _MAX_VISIBLE_QUEUED), 1):
            lines.append(Content.assemble("  ", (f"#{i}", "dim"), f" {shorten(item)}"))

        if count > _MAX_VISIBLE_QUEUED:
            remaining = count - _MAX_VISIBLE_QUEUED
            lines.append(Content.styled(f"  ... +{remaining} {_('more')}", "dim"))

        self.update(Content("\n").join(lines))


class SystemOutputWidget(Static):
    """Dedicated TUI widget displaying system notifications and slash command outputs."""

    can_focus = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.display = False

    def show_output(self, content: str | Text | Content, title: str | None = None) -> None:
        self.display = True
        display_title = title or _("System Output")
        header = Content.assemble(
            (f"⚙ {display_title}", f"bold {ACCENT_SKY}"),
            "  ",
            (f"({_('esc to dismiss')})", "dim"),
        )
        body = Content.from_rich_text(content) if isinstance(content, Text) else content
        self.update(Content.assemble(header, "\n", body))

    def show_notice(self, notice: str | Text | Content) -> None:
        self.display = True
        self.update(notice if isinstance(notice, Content) else Content.from_rich_text(notice))

    def clear_output(self) -> None:
        self.display = False
        self.update("")
