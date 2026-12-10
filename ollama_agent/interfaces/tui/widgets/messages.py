"""Chat message and event widgets for user prompts and agent turn output."""

from __future__ import annotations

import time
from typing import Any, Literal

from rich.markup import escape
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Container
from textual.timer import Timer
from textual.widgets import Collapsible, Markdown, Static

from ....i18n import _
from ..theme import (
    ACCENT_AMBER,
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_SKY,
    ACCENT_STEALTH,
    FG_MUTED,
    FG_PRIMARY,
    FG_SECONDARY,
)

_TEXT_FLUSH_INTERVAL = 0.1
_MIN_THINKING_DURATION_SECS = 0.1
_MS_PER_SECOND = 1000
_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_SPINNER_INTERVAL = 0.1

OutcomeVariant = Literal["approved", "edited", "rejected", "allowed", "answered", "cancelled", "info"]

_OUTCOME_STYLES: dict[OutcomeVariant, tuple[str, str]] = {
    "approved": (ACCENT_EMERALD, "✓"),
    "edited": (ACCENT_AMBER, "✎"),
    "rejected": (ACCENT_CORAL, "✗"),
    "allowed": (ACCENT_SKY, "✓"),
    "answered": (ACCENT_SKY, "💬"),
    "cancelled": (ACCENT_CORAL, "✗"),
    "info": (FG_SECONDARY, "•"),
}
_MERGEABLE_VARIANTS: frozenset[OutcomeVariant] = frozenset({"approved", "allowed", "edited"})


def _format_duration(duration_ms: int | None) -> str:
    if duration_ms is None:
        return ""
    if duration_ms < _MS_PER_SECOND:
        return f"{duration_ms}ms"
    return f"{duration_ms / _MS_PER_SECOND:.1f}s"


class UserMessage(Container):
    """Rendered user prompt."""

    def __init__(self, text: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.text = text

    def compose(self) -> ComposeResult:
        yield Static(
            f"[bold {ACCENT_SKY}]❯ {_('you')}[/bold {ACCENT_SKY}]",
            classes="msg-role user-role",
        )
        yield Static(self.text, markup=False, classes="msg-content user-content")


class ApprovalOutcomeMessage(Static):
    """Record of a human-in-the-loop approval decision or Q&A exchange."""

    def __init__(
        self,
        summary: str = "",
        *,
        variant: OutcomeVariant = "info",
        tool_name: str | None = None,
        agent_name: str | None = None,
        arg_summary: str = "",
        outcome_label: str = "",
        question: str = "",
        **kwargs: Any,
    ) -> None:
        self.variant: OutcomeVariant = variant
        self.tool_name = tool_name
        self.agent_name = agent_name
        self.outcome_label = outcome_label
        self.mergeable = variant in _MERGEABLE_VARIANTS and tool_name is not None and bool(outcome_label)

        prefix = f"[{ACCENT_STEALTH}]{escape(f'[{agent_name}]')}[/{ACCENT_STEALTH}] " if agent_name else ""
        if question:
            markup = (
                f"[{ACCENT_SKY}]💬[/{ACCENT_SKY}] {prefix}[{FG_PRIMARY}]{escape(question)}[/{FG_PRIMARY}]\n"
                f"  [{FG_MUTED}]↳[/{FG_MUTED}] [bold {ACCENT_SKY}]{escape(summary)}[/bold {ACCENT_SKY}]"
            )
        elif tool_name and outcome_label:
            color, icon = _OUTCOME_STYLES[variant]
            arg_part = f"  [{FG_SECONDARY}]{escape(arg_summary)}[/{FG_SECONDARY}]" if arg_summary else ""
            markup = (
                f"[bold {color}]{icon}[/bold {color}] {prefix}"
                f"[bold {FG_PRIMARY}]{escape(tool_name)}[/bold {FG_PRIMARY}]{arg_part}  "
                f"[{FG_MUTED}]·[/{FG_MUTED}] [{color}]{escape(outcome_label)}[/{color}]"
            )
        else:
            color, icon = _OUTCOME_STYLES[variant]
            markup = f"[bold {color}]{icon}[/bold {color}] {prefix}[{color}]{escape(summary)}[/{color}]"

        super().__init__(markup, **kwargs)
        self.add_class("activity-step")


class ToolCallMessage(Static):
    """Live single-line tool execution step with spinner and completion metadata."""

    def __init__(
        self,
        tool_name: str,
        agent_name: str | None = None,
        *,
        summary: str = "",
        call_id: str | None = None,
        approval_tag: str = "",
        approval_variant: OutcomeVariant = "approved",
        **kwargs: Any,
    ) -> None:
        self.tool_name = tool_name
        self.agent_name = agent_name
        self.summary = summary
        self.call_id = call_id
        self.approval_tag = approval_tag
        self.approval_variant: OutcomeVariant = approval_variant
        self._status: Literal["running", "ok", "error", "stopped"] = "running"
        self._output_len: int | None = None
        self._duration_ms: int | None = None
        self._frame = 0
        self._spinner_timer: Timer | None = None
        super().__init__(self._format_markup(), **kwargs)
        self.add_class("activity-step")

    def on_mount(self) -> None:
        self.resume_spinner()

    def on_unmount(self) -> None:
        self.stop_spinner()

    def _tick_spinner(self) -> None:
        self._frame = (self._frame + 1) % len(_SPINNER_FRAMES)
        self.update(self._format_markup())

    def resume_spinner(self) -> None:
        if self._status == "running" and self._spinner_timer is None and self.is_attached:
            self._spinner_timer = self.set_interval(_SPINNER_INTERVAL, self._tick_spinner)

    def stop_spinner(self) -> None:
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
            self._spinner_timer = None

    def stop(self) -> None:
        self.stop_spinner()
        if self._status == "running":
            self._status = "stopped"
            self.update(self._format_markup())

    def complete(
        self,
        *,
        output_len: int,
        duration_ms: int | None = None,
        is_error: bool = False,
    ) -> None:
        self.stop_spinner()
        self._status = "error" if is_error else "ok"
        self._output_len = output_len
        self._duration_ms = duration_ms
        self.update(self._format_markup())

    def _status_style(self) -> tuple[str, str]:
        if self._status == "running":
            return f"[{ACCENT_AMBER}]{_SPINNER_FRAMES[self._frame]}[/{ACCENT_AMBER}]", FG_PRIMARY
        if self._status == "ok":
            return f"[{ACCENT_EMERALD}]✓[/{ACCENT_EMERALD}]", FG_PRIMARY
        if self._status == "stopped":
            return f"[{FG_MUTED}]•[/{FG_MUTED}]", FG_SECONDARY
        return f"[{ACCENT_CORAL}]✗[/{ACCENT_CORAL}]", ACCENT_CORAL

    def _format_markup(self) -> str:
        icon, name_color = self._status_style()
        prefix = f"[{ACCENT_STEALTH}]{escape(f'[{self.agent_name}]')}[/{ACCENT_STEALTH}] " if self.agent_name else ""
        summary_part = f"  [{FG_SECONDARY}]{escape(self.summary)}[/{FG_SECONDARY}]" if self.summary else ""
        meta: list[str] = []
        if self.approval_tag:
            tag_color = _OUTCOME_STYLES[self.approval_variant][0]
            meta.append(f"[{tag_color}]{escape(self.approval_tag)}[/{tag_color}]")
        if self._output_len is not None:
            meta.append(f"[{FG_MUTED}]{escape(_('{output_len} chars', output_len=self._output_len))}[/{FG_MUTED}]")
        if dur := _format_duration(self._duration_ms):
            meta.append(f"[{FG_MUTED}]{dur}[/{FG_MUTED}]")
        sep = f" [{FG_MUTED}]·[/{FG_MUTED}] "
        meta_part = f"  [{FG_MUTED}]·[/{FG_MUTED}] {sep.join(meta)}" if meta else ""
        return (
            f"{icon} {prefix}[bold {name_color}]{escape(self.tool_name)}[/bold {name_color}]{summary_part}{meta_part}"
        )


class AgentResponse(Container):
    """Container representing the agent's turn.

    It dynamically hosts thinking, text responses, and tool calls in order.
    """

    def __init__(self, initial_text: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.initial_text = initial_text
        self._header = Static(
            f"[bold {ACCENT_EMERALD}]◆ {_('agent')}[/bold {ACCENT_EMERALD}]",
            classes="msg-role agent-role",
        )
        self.current_thinking: Collapsible | None = None
        self.current_thinking_text: Static | None = None
        self._thinking_chunks: list[str] = []
        self._thinking_started: float | None = None
        self.current_text_widget: Markdown | None = None
        self._text_chunks: list[str] = [initial_text] if initial_text else []
        self.thinking_timer: Timer | None = None
        self._thinking_dots_count = 3
        self._text_update_timer: Timer | None = None
        self._last_text_update = 0.0
        self._has_activity = False
        self._active_tools: list[ToolCallMessage] = []
        self._pending_approvals: list[ApprovalOutcomeMessage] = []

    def compose(self) -> ComposeResult:
        yield self._header
        if self.initial_text:
            self.current_text_widget = Markdown(self.initial_text, classes="msg-content agent-content")
            yield self.current_text_widget

    def _animate_thinking(self) -> None:
        if self.current_thinking is not None:
            self._thinking_dots_count = (self._thinking_dots_count % 3) + 1
            dots = " ·" * self._thinking_dots_count
            self.current_thinking.title = f"{_('Thinking')}{dots}"

    def _stop_thinking_animation(self) -> None:
        if self.thinking_timer is not None:
            self.thinking_timer.stop()
            self.thinking_timer = None
        if self.current_thinking is not None:
            self.current_thinking.remove_class("thinking-active")
            title = _("Thought process")
            if self._thinking_started is not None:
                elapsed = time.monotonic() - self._thinking_started
                if elapsed >= _MIN_THINKING_DURATION_SECS:
                    title = f"{title} · {elapsed:.1f}s"
            self.current_thinking.title = title
            self._thinking_started = None

    def append_thinking(self, delta: str) -> None:
        self.flush_text()
        self.current_text_widget = None
        self._has_activity = True
        if self.current_thinking is None:
            app: Any = self.app
            collapse_default = app.repl.runtime.settings.runtime.collapse_thinking
            self.current_thinking_text = Static("", classes="msg-content thinking-body")
            self._thinking_chunks = []
            self.current_thinking = Collapsible(
                self.current_thinking_text,
                title=_("Thinking ···"),
                collapsed=collapse_default,
                classes="activity-step thinking-step thinking-active",
            )
            self.mount(self.current_thinking)
            self._thinking_dots_count = 3
            self._thinking_started = time.monotonic()
            self.thinking_timer = self.set_interval(0.5, self._animate_thinking)

        if self.current_thinking_text is not None:
            self._thinking_chunks.append(delta)
            self.current_thinking_text.update(Text("".join(self._thinking_chunks), style=f"dim italic {FG_SECONDARY}"))

    def append_text(self, delta: str) -> None:
        self._stop_thinking_animation()
        self.current_thinking = None
        self.current_thinking_text = None
        if self.current_text_widget is None:
            classes = "msg-content agent-content after-activity" if self._has_activity else "msg-content agent-content"
            self.current_text_widget = Markdown("", classes=classes)
            self.mount(self.current_text_widget)
            self._text_chunks = []
        self._text_chunks.append(delta)

        now = time.monotonic()
        if now - self._last_text_update > _TEXT_FLUSH_INTERVAL:
            self.flush_text()
        elif self._text_update_timer is None:
            self._text_update_timer = self.set_timer(_TEXT_FLUSH_INTERVAL, self.flush_text)

    def flush_text(self) -> None:
        if self._text_update_timer is not None:
            self._text_update_timer.stop()
            self._text_update_timer = None
        if self.current_text_widget is not None:
            self.current_text_widget.update("".join(self._text_chunks))
        self._last_text_update = time.monotonic()

    def on_unmount(self) -> None:
        self.finish_generation()

    def finish_generation(self, *, preserve_active: bool = False) -> None:
        self.flush_text()
        self._stop_thinking_animation()
        if preserve_active:
            for tool in self._active_tools:
                tool.stop_spinner()
            return
        for tool in self._active_tools:
            tool.stop()
        self._active_tools.clear()
        self._pending_approvals.clear()

    def _reset_active_stream(self) -> None:
        self.flush_text()
        self._stop_thinking_animation()
        self.current_thinking = None
        self.current_thinking_text = None
        self.current_text_widget = None

    def _consume_pending_approval(self, name: str, agent: str | None) -> tuple[str, OutcomeVariant]:
        for idx, outcome in enumerate(self._pending_approvals):
            if outcome.tool_name == name and outcome.agent_name == agent:
                self._pending_approvals.pop(idx)
                if outcome.parent is not None:
                    outcome.remove()
                return outcome.outcome_label, outcome.variant
        return "", "approved"

    def _pop_active_tool(
        self,
        *,
        agent: str | None,
        name: str | None,
        call_id: str | None,
    ) -> ToolCallMessage | None:
        if call_id:
            for idx, widget in enumerate(self._active_tools):
                if widget.call_id == call_id:
                    return self._active_tools.pop(idx)
            return None
        for idx in range(len(self._active_tools) - 1, -1, -1):
            widget = self._active_tools[idx]
            if widget.agent_name == agent and (name is None or widget.tool_name == name):
                return self._active_tools.pop(idx)
        return None

    def add_tool_call(
        self,
        name: str,
        agent: str | None = None,
        *,
        summary: str = "",
        call_id: str | None = None,
    ) -> ToolCallMessage:
        self._reset_active_stream()
        self._has_activity = True
        if call_id:
            for existing in self._active_tools:
                if existing.call_id == call_id:
                    existing.resume_spinner()
                    return existing
        approval_tag, approval_variant = self._consume_pending_approval(name, agent)
        widget = ToolCallMessage(
            tool_name=name,
            agent_name=agent,
            summary=summary,
            call_id=call_id,
            approval_tag=approval_tag,
            approval_variant=approval_variant,
        )
        self._active_tools.append(widget)
        self.mount(widget)
        return widget

    def complete_tool_call(
        self,
        output_len: int,
        agent: str | None = None,
        *,
        name: str | None = None,
        call_id: str | None = None,
        duration_ms: int | None = None,
        is_error: bool = False,
    ) -> ToolCallMessage:
        widget = self._pop_active_tool(agent=agent, name=name, call_id=call_id)
        if widget is not None:
            widget.complete(output_len=output_len, duration_ms=duration_ms, is_error=is_error)
            return widget
        self._reset_active_stream()
        self._has_activity = True
        widget = ToolCallMessage(tool_name=name or "tool", agent_name=agent, call_id=call_id)
        widget.complete(output_len=output_len, duration_ms=duration_ms, is_error=is_error)
        self.mount(widget)
        return widget

    def add_error(self, content: str) -> None:
        self._reset_active_stream()
        self.mount(
            Static(
                f"[bold {ACCENT_CORAL}]✕ {_('Error:')}[/bold {ACCENT_CORAL}] "
                f"[{ACCENT_CORAL}]{escape(content)}[/{ACCENT_CORAL}]",
                classes="system-message",
            )
        )

    def add_warning(self, content: str) -> None:
        self._reset_active_stream()
        self.mount(
            Static(
                f"[bold {ACCENT_AMBER}]⚠ {_('Warning:')}[/bold {ACCENT_AMBER}] "
                f"[{ACCENT_AMBER}]{escape(content)}[/{ACCENT_AMBER}]",
                classes="system-message warning-message",
            )
        )

    def add_approval_outcome(
        self,
        summary: str = "",
        *,
        variant: OutcomeVariant = "info",
        tool_name: str | None = None,
        agent_name: str | None = None,
        arg_summary: str = "",
        outcome_label: str = "",
        question: str = "",
    ) -> ApprovalOutcomeMessage:
        self._reset_active_stream()
        self._has_activity = True
        widget = ApprovalOutcomeMessage(
            summary,
            variant=variant,
            tool_name=tool_name,
            agent_name=agent_name,
            arg_summary=arg_summary,
            outcome_label=outcome_label,
            question=question,
        )
        self.mount(widget)
        if widget.mergeable:
            self._pending_approvals.append(widget)
        return widget
