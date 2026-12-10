"""Header widget displaying agent status and context window usage."""

from __future__ import annotations

from typing import Any

from textual.content import Content
from textual.widgets import Static

from ....i18n import _
from ..protocols import REPLProtocol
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

BRAND_CONTENT = Content.styled("◆ ollama-agent", f"bold {ACCENT_SKY}")


def get_session_metadata(repl: REPLProtocol) -> tuple[str, str, str | None]:
    """Return active ``(model_name, reasoning_effort, rag_database)`` for *repl*."""
    ms = repl.runtime.settings.model
    return ms.name, ms.reasoning_effort, repl.active_rag_database


def format_rag_badge(rag_db: str | None) -> Content | None:
    """Return styled Content for the active RAG database badge, or ``None``."""
    if not rag_db:
        return None
    return Content.assemble((_("RAG:"), FG_SECONDARY), " ", (rag_db, f"bold {ACCENT_VIOLET}"))


def _format_context_info(tokens: int, eff_ctx: int, ms_context_window: int | str) -> Content | None:
    num_ctx = 0
    if eff_ctx > 0:
        num_ctx = eff_ctx
    elif isinstance(ms_context_window, int):
        num_ctx = ms_context_window

    if num_ctx <= 0:
        return None

    pct = int((tokens / num_ctx) * 100)
    if pct > _CTX_PCT_CRITICAL:
        color = ACCENT_CORAL
    elif pct > _CTX_PCT_WARNING:
        color = ACCENT_AMBER
    else:
        color = ACCENT_SKY

    tok_str = f"{tokens / _KILO_TOKENS:.1f}k" if tokens >= _KILO_TOKENS else str(tokens)
    ctx_str = f"{num_ctx / _KILO_TOKENS:.1f}k" if num_ctx >= _KILO_TOKENS else str(num_ctx)
    return Content.assemble((_("Context:"), FG_SECONDARY), " ", (f"{tok_str}/{ctx_str} ({pct}%)", f"bold {color}"))


class AgentHeader(Static):
    """Dynamic TUI Header displaying agent status information."""

    def __init__(self, repl: REPLProtocol, **kwargs: Any) -> None:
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

        parts: list[Content] = [
            BRAND_CONTENT,
            Content.assemble((_("Model:"), FG_SECONDARY), " ", (model_name, f"bold {FG_PRIMARY}")),
        ]
        if ctx_info is not None:
            parts.append(ctx_info)
        parts.append(Content.assemble((_("Effort:"), FG_SECONDARY), " ", (effort, FG_PRIMARY)))
        if rag_badge := format_rag_badge(rag_db):
            parts.append(rag_badge)
        if self.repl.runtime.yolo_mode:
            parts.append(Content.styled(f" {_('YOLO: ON')} ", f"bold {BG_CANVAS} on {ACCENT_CORAL}"))
        if self.repl.runtime.stealth_mode:
            parts.append(Content.styled(f" {_('STEALTH: ON')} ", f"bold {BG_CANVAS} on {ACCENT_STEALTH}"))

        sep = Content.assemble("  ", ("│", BORDER_DEFAULT), "  ")
        self.update(sep.join(parts))
