"""Streaming renderer that dynamically updates Textual widgets."""

from __future__ import annotations

from typing import Any

from textual.app import App
from textual.containers import ScrollableContainer

from ...agent import AgentRuntime
from ...streaming import StreamingRenderer
from .widgets.messages import AgentResponse


class _TUIStreamingRenderer(StreamingRenderer):
    """Bridge connecting streaming event callbacks to Textual TUI widgets."""

    def __init__(self, app: App[None], scroll: ScrollableContainer, widget: AgentResponse) -> None:
        self.scroll = scroll
        self.widget = widget
        self.last_interrupt: dict[str, Any] | None = None
        self._auto_scroll = True
        self._last_scroll_y = scroll.scroll_y
        self._last_max_scroll_y = scroll.max_scroll_y
        self._at_bottom = scroll.scroll_y >= scroll.max_scroll_y - 1
        self._closed = False
        self._timer = app.set_interval(0.1, self._do_scroll)

    def _update_auto_scroll(self) -> None:
        cur_y = self.scroll.scroll_y
        cur_max = self.scroll.max_scroll_y
        if self._auto_scroll:
            scrolled_up = cur_y < self._last_scroll_y and cur_max >= self._last_max_scroll_y
            moved_off_bottom = self._at_bottom and cur_max == self._last_max_scroll_y and cur_y < cur_max - 1
            if scrolled_up or moved_off_bottom:
                self._auto_scroll = False
        elif cur_y > self._last_scroll_y and cur_y >= cur_max:
            self._auto_scroll = True
        self._at_bottom = cur_y >= cur_max - 1
        self._last_scroll_y = cur_y
        self._last_max_scroll_y = cur_max

    def _do_scroll(self) -> None:
        self._update_auto_scroll()
        if self._auto_scroll:
            self.scroll.scroll_end(animate=False, immediate=True)
            self._last_scroll_y = self.scroll.scroll_y
            self._last_max_scroll_y = self.scroll.max_scroll_y
            self._at_bottom = self._last_scroll_y >= self._last_max_scroll_y - 1

    def on_text_delta(self, event: dict[str, Any]) -> None:
        self.widget.append_text(event["content"])
        self._update_auto_scroll()

    def on_reasoning_delta(self, event: dict[str, Any]) -> None:
        self.widget.append_thinking(event["content"])
        self._update_auto_scroll()

    def on_tool_call(self, event: dict[str, Any]) -> None:
        self.widget.add_tool_call(
            name=event["name"],
            agent=event.get("agent_name"),
            summary=event.get("summary", ""),
            call_id=event.get("call_id"),
        )
        self._update_auto_scroll()

    def on_tool_output(self, event: dict[str, Any]) -> None:
        self.widget.complete_tool_call(
            output_len=event["output_len"],
            agent=event.get("agent_name"),
            name=event.get("name"),
            call_id=event.get("call_id"),
            duration_ms=event.get("duration_ms"),
            is_error=bool(event.get("is_error", False)),
        )
        self._update_auto_scroll()

    def on_error(self, event: dict[str, Any]) -> None:
        self.widget.add_error(event["content"])
        self._update_auto_scroll()

    def on_warning(self, event: dict[str, Any]) -> None:
        self.widget.add_warning(event["content"])
        self._update_auto_scroll()

    async def handle_interrupt(self, event: dict[str, Any], _runtime: AgentRuntime) -> dict[str, Any] | None:
        self.last_interrupt = event
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self.widget.finish_generation(preserve_active=self.last_interrupt is not None)
        self._update_auto_scroll()
        if self._auto_scroll:
            self.scroll.scroll_end(animate=False)
