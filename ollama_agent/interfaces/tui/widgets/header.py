"""Header widget displaying agent status and context window usage."""

from __future__ import annotations

from typing import Any

from rich.markup import escape
from textual.widgets import Static

from ....i18n import _
from ..theme import (
    ACCENT_AMBER,
    ACCENT_CORAL,
    ACCENT_SKY,
    ACCENT_STEALTH,
    ACCENT_VIOLET,
    BG_CANVAS,
    BORDER_DEFAULT,
    FG_PRIMARY,
    FG_SECONDARY,
)

_CTX_PCT_CRITICAL = 90
_CTX_PCT_WARNING = 75
_KILO_TOKENS = 1000


def _format_context_info(tokens: int, eff_ctx: int, ms_context_window: int | str) -> str:
    num_ctx = 0
    if eff_ctx > 0:
        num_ctx = eff_ctx
    elif isinstance(ms_context_window, int):
        num_ctx = ms_context_window
    elif ms_context_window.isdigit():
        num_ctx = int(ms_context_window)

    if num_ctx <= 0:
        return ""

    pct = int((tokens / num_ctx) * 100)
    if pct > _CTX_PCT_CRITICAL:
        color = ACCENT_CORAL
    elif pct > _CTX_PCT_WARNING:
        color = ACCENT_AMBER
    else:
        color = ACCENT_SKY

    tok_str = f"{tokens / _KILO_TOKENS:.1f}k" if tokens >= _KILO_TOKENS else str(tokens)
    ctx_str = f"{num_ctx / _KILO_TOKENS:.1f}k" if num_ctx >= _KILO_TOKENS else str(num_ctx)
    ctx_label = _("Context:")
    return f"[{FG_SECONDARY}]{ctx_label}[/{FG_SECONDARY}] [bold {color}]{tok_str}/{ctx_str} ({pct}%)[/bold {color}]"


class AgentHeader(Static):
    """Dynamic TUI Header displaying agent status information."""

    def __init__(self, repl: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.repl = repl

    def on_mount(self) -> None:
        self.update_header()

    def update_header(self) -> None:
        ms = self.repl.runtime.settings.model
        tokens = self.repl.runtime.last_context_tokens
        eff_ctx = self.repl.runtime.effective_context_window
        ctx_info = _format_context_info(tokens, eff_ctx, ms.context_window)

        rag_ctx = self.repl._rag_ctx
        rag_db = rag_ctx.rag_manager.current_database if rag_ctx else None

        parts = [
            f"[bold {ACCENT_SKY}]◆ ollama-agent[/bold {ACCENT_SKY}]",
            f"[{FG_SECONDARY}]{_('Model:')}[/{FG_SECONDARY}] [bold {FG_PRIMARY}]{escape(ms.name)}[/bold {FG_PRIMARY}]",
        ]
        if ctx_info:
            parts.append(ctx_info)
        parts.append(
            f"[{FG_SECONDARY}]{_('Effort:')}[/{FG_SECONDARY}] "
            f"[{FG_PRIMARY}]{escape(ms.reasoning_effort)}[/{FG_PRIMARY}]"
        )
        if rag_db:
            parts.append(
                f"[{FG_SECONDARY}]{_('RAG:')}[/{FG_SECONDARY}] "
                f"[bold {ACCENT_VIOLET}]{escape(rag_db)}[/bold {ACCENT_VIOLET}]"
            )
        if self.repl.runtime.yolo_mode:
            parts.append(f"[bold {BG_CANVAS} on {ACCENT_CORAL}] {_('YOLO: ON')} [/bold {BG_CANVAS} on {ACCENT_CORAL}]")
        if self.repl.runtime.stealth_mode:
            parts.append(
                f"[bold {BG_CANVAS} on {ACCENT_STEALTH}] {_('STEALTH: ON')} [/bold {BG_CANVAS} on {ACCENT_STEALTH}]"
            )

        sep = f"  [{BORDER_DEFAULT}]│[/]  "
        self.update(sep.join(parts))
