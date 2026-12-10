"""Header widget displaying agent status and context window usage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from ..repl import OllamaREPL

_CTX_PCT_CRITICAL = 90
_CTX_PCT_WARNING = 75
_KILO_TOKENS = 1000

BRAND_MARKUP = f"[bold {ACCENT_SKY}]◆ ollama-agent[/bold {ACCENT_SKY}]"


def get_session_metadata(repl: OllamaREPL) -> tuple[str, str, str | None]:
    """Return active ``(model_name, reasoning_effort, rag_database)`` for *repl*."""
    ms = repl.runtime.settings.model
    rag_db = repl.active_rag_database
    return ms.name, ms.reasoning_effort, rag_db if isinstance(rag_db, str) else None


def format_rag_badge(rag_db: str | None) -> str | None:
    """Return Rich markup for the active RAG database badge, or ``None``."""
    if not rag_db:
        return None
    return (
        f"[{FG_SECONDARY}]{escape(_('RAG:'))}[/{FG_SECONDARY}] "
        f"[bold {ACCENT_VIOLET}]{escape(rag_db)}[/bold {ACCENT_VIOLET}]"
    )


def _format_context_info(tokens: int, eff_ctx: int, ms_context_window: int | str) -> str:
    num_ctx = 0
    if eff_ctx > 0:
        num_ctx = eff_ctx
    elif isinstance(ms_context_window, int):
        num_ctx = ms_context_window
    elif ms_context_window.isascii() and ms_context_window.isdigit():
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
    ctx_label = escape(_("Context:"))
    return f"[{FG_SECONDARY}]{ctx_label}[/{FG_SECONDARY}] [bold {color}]{tok_str}/{ctx_str} ({pct}%)[/bold {color}]"


class AgentHeader(Static):
    """Dynamic TUI Header displaying agent status information."""

    def __init__(self, repl: OllamaREPL, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.repl = repl

    def on_mount(self) -> None:
        self.update_header()

    def update_header(self) -> None:
        model_name, effort, rag_db = get_session_metadata(self.repl)
        ms = self.repl.runtime.settings.model
        ctx_info = _format_context_info(
            self.repl.runtime.last_context_tokens,
            self.repl.runtime.effective_context_window,
            ms.context_window,
        )

        parts = [
            BRAND_MARKUP,
            f"[{FG_SECONDARY}]{escape(_('Model:'))}[/{FG_SECONDARY}] "
            f"[bold {FG_PRIMARY}]{escape(model_name)}[/bold {FG_PRIMARY}]",
        ]
        if ctx_info:
            parts.append(ctx_info)
        parts.append(
            f"[{FG_SECONDARY}]{escape(_('Effort:'))}[/{FG_SECONDARY}] [{FG_PRIMARY}]{escape(effort)}[/{FG_PRIMARY}]"
        )
        if rag_badge := format_rag_badge(rag_db):
            parts.append(rag_badge)
        if self.repl.runtime.yolo_mode:
            parts.append(
                f"[bold {BG_CANVAS} on {ACCENT_CORAL}] {escape(_('YOLO: ON'))} [/bold {BG_CANVAS} on {ACCENT_CORAL}]"
            )
        if self.repl.runtime.stealth_mode:
            parts.append(
                f"[bold {BG_CANVAS} on {ACCENT_STEALTH}] "
                f"{escape(_('STEALTH: ON'))} [/bold {BG_CANVAS} on {ACCENT_STEALTH}]"
            )

        sep = f"  [{BORDER_DEFAULT}]│[/]  "
        self.update(sep.join(parts))
