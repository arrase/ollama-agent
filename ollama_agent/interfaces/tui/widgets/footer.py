"""Footer widget displaying active modes, keyboard shortcuts, and queue status."""

from __future__ import annotations

from typing import Any

from rich.markup import escape
from textual.widgets import Static

from ....i18n import _
from ....streaming import PendingAction, build_approval_options
from ..theme import ACCENT_AMBER, ACCENT_SKY, BORDER_DEFAULT, FG_MUTED, FG_SECONDARY

_DEFAULT_APPROVAL_DECISIONS: tuple[str, ...] = ("approve", "edit", "reject")


def _key_hint(key: str, label: str, *, compact: bool = False) -> str:
    sep = ":" if compact else " "
    return f"[bold {FG_SECONDARY}]{escape(key)}[/bold {FG_SECONDARY}]{sep}[{FG_MUTED}]{escape(label)}[/{FG_MUTED}]"


def _format_approval_menu(allowed: tuple[str, ...] | None) -> str:
    decisions = allowed if allowed is not None else _DEFAULT_APPROVAL_DECISIONS
    probe = PendingAction(name="", args={}, allowed_decisions=decisions)
    parts = [f"[bold {ACCENT_AMBER}]⚠ {escape(_('Approval required:'))}[/bold {ACCENT_AMBER}]"]
    for opt in build_approval_options(probe):
        key = "esc" if opt.action_id == "cancel" else opt.key
        parts.append(_key_hint(key, opt.short_label, compact=True))
    return " ".join(parts)


def _format_approval_footer(mode: str, allowed: tuple[str, ...] | None) -> str:
    if mode == "question":
        return "  ".join(
            [
                f"[bold {ACCENT_SKY}]💬 {escape(_('Input required:'))}[/bold {ACCENT_SKY}]",
                _key_hint("enter", _("send")),
                _key_hint("esc", _("cancel")),
            ]
        )
    if mode == "input":
        return "  ".join(
            [
                f"[bold {ACCENT_AMBER}]⚠ {escape(_('Input required:'))}[/bold {ACCENT_AMBER}]",
                _key_hint("enter", _("confirm")),
                _key_hint("esc", _("back")),
            ]
        )
    if mode == "editor":
        return "  ".join(
            [
                f"[bold {ACCENT_AMBER}]⚠ {escape(_('Edit arguments:'))}[/bold {ACCENT_AMBER}]",
                _key_hint("^s", _("save")),
                _key_hint("esc", _("back")),
            ]
        )
    return _format_approval_menu(allowed)


class AgentFooter(Static):
    """Dynamic TUI Footer displaying keyboard shortcuts and live status."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._is_generating = False
        self._is_approval = False
        self._approval_mode: str | None = None
        self._approval_allowed: tuple[str, ...] | None = None
        self._queued_count = 0

    def on_mount(self) -> None:
        self.update_footer()

    def set_generating(self, is_generating: bool) -> None:  # noqa: FBT001
        self._is_generating = is_generating
        self.update_footer()

    def set_approval(
        self,
        is_approval: bool,  # noqa: FBT001
        *,
        mode: str | None = None,
        allowed: tuple[str, ...] | None = None,
    ) -> None:
        self._is_approval = is_approval
        if not is_approval:
            self._approval_mode = None
            self._approval_allowed = None
        else:
            self._approval_mode = mode or "menu"
            self._approval_allowed = allowed
        self.update_footer()

    def set_queued_count(self, count: int) -> None:
        self._queued_count = count
        self.update_footer()

    def update_footer(self) -> None:
        queue_info = (
            f"  [{BORDER_DEFAULT}]│[/]  "
            f"[bold {ACCENT_SKY}]⏳ {escape(_('{count} queued', count=self._queued_count))}[/bold {ACCENT_SKY}]"
            if self._queued_count > 0
            else ""
        )
        if self._is_approval and self._approval_mode is not None:
            body = _format_approval_footer(self._approval_mode, self._approval_allowed)
        elif self._is_generating:
            body = (
                f"[bold {ACCENT_SKY}]⟡ {escape(_('Generating response...'))}[/bold {ACCENT_SKY}]"
                f"  [{BORDER_DEFAULT}]·[/]  "
                f"[{FG_MUTED}]{escape(_('press esc or ^C to interrupt'))}[/{FG_MUTED}]"
            )
        else:
            sep = f"  [{BORDER_DEFAULT}]·[/]  "
            body = sep.join(
                [
                    _key_hint("enter", _("send")),
                    _key_hint("\\+enter", _("newline")),
                    _key_hint("tab", _("complete")),
                    _key_hint("↑↓", _("history")),
                    _key_hint("esc", _("interrupt")),
                    _key_hint("/", _("commands")),
                ]
            )
        self.update(f"{body}{queue_info}")
