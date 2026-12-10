"""Base classes for streaming renderers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from ..agent import AgentRuntime


class StreamingRenderer(ABC):
    """Abstract base class for streaming renderers."""

    _EVENT_HANDLERS: ClassVar[dict[str, str]] = {
        "text_delta": "on_text_delta",
        "reasoning_delta": "on_reasoning_delta",
        "tool_call": "on_tool_call",
        "tool_output": "on_tool_output",
        "error": "on_error",
        "warning": "on_warning",
    }

    def on_event(self, event: dict[str, Any]) -> None:
        """Dispatch event to type-specific handler."""
        handler_name = self._EVENT_HANDLERS.get(event["type"])
        if handler_name is not None:
            getattr(self, handler_name)(event)

    @abstractmethod
    def on_text_delta(self, event: dict[str, Any]) -> None:
        """Handle a text delta event."""

    @abstractmethod
    def on_reasoning_delta(self, event: dict[str, Any]) -> None:
        """Handle a reasoning delta event."""

    @abstractmethod
    def on_tool_call(self, event: dict[str, Any]) -> None:
        """Handle a tool call event."""

    @abstractmethod
    def on_tool_output(self, event: dict[str, Any]) -> None:
        """Handle a tool output event."""

    @abstractmethod
    def on_error(self, event: dict[str, Any]) -> None:
        """Handle an error event."""

    @abstractmethod
    def on_warning(self, event: dict[str, Any]) -> None:
        """Handle a warning event."""

    @abstractmethod
    async def handle_interrupt(self, event: dict[str, Any], runtime: AgentRuntime) -> dict[str, Any] | None:
        """Handle an interrupt event. Returning None aborts the run."""

    @abstractmethod
    def close(self) -> None:
        """Clean up renderer resources."""
