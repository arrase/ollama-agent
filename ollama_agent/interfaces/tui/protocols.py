"""Structural protocols breaking cyclic dependencies across TUI modules."""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable
from typing import Protocol, TypeVar

from rich.console import Console
from rich.text import Text
from textual.content import Content
from textual.geometry import Size
from textual.widget import Widget

from ...agent import AgentRuntime
from ...skills import SkillsContext
from ...tasks import TasksContext
from ..commands.dispatch import REPLHandler

_WidgetT = TypeVar("_WidgetT", bound=Widget)


class REPLProtocol(Protocol):
    """Structural interface of the TUI REPL controller."""

    runtime: AgentRuntime
    console: Console
    task_ctx: TasksContext
    skills_ctx: SkillsContext
    app: TUIAppProtocol

    @property
    def active_rag_database(self) -> str | None: ...

    @property
    def active_rag_warning(self) -> str | None:
        """Return the active RAG embedding model mismatch warning, if any."""

    def list_rag_database_names(self) -> list[str]: ...

    def get_commands(self, console: Console | None = None) -> dict[str, REPLHandler]: ...

    def start_new_session(self) -> str: ...

    def apply_yolo(self, args: list[str]) -> str: ...

    async def apply_stealth(self, args: list[str]) -> str: ...

    def apply_queue(self, args: list[str]) -> str: ...


class TUIAppProtocol(Protocol):
    """Structural interface of the Textual TUI application."""

    repl: REPLProtocol

    @property
    def size(self) -> Size: ...

    @property
    def prompt_queue(self) -> deque[str]: ...

    @property
    def is_approval_pending(self) -> bool: ...

    def query_one(self, selector: str, expect_type: type[_WidgetT]) -> _WidgetT: ...

    def exit(self) -> None: ...

    def set_generating_state(self, *, active: bool) -> None: ...

    def reset_cancel_notice(self) -> None: ...

    def notify_execution_interrupted(self) -> None: ...

    def sync_welcome(self, *, show: bool) -> None: ...

    def refresh_welcome(self) -> None: ...

    def refresh_header(self) -> None: ...

    def show_system_output(self, content: str | Text | Content, title: str | None = None) -> None: ...

    def show_system_notice(self, notice: str | Text | Content) -> None: ...

    def update_mode_ui(self) -> None: ...

    def update_queue_ui(self) -> None: ...

    def process_next_in_queue(self) -> None: ...

    def hide_autocomplete(self) -> None: ...

    def accept_completion(self, option_index: int) -> None: ...

    def deferred_scroll(self) -> None: ...

    def set_post_stream_cleanup(self, cleanup: Callable[[], Awaitable[None]]) -> None: ...

    async def run_post_stream_cleanup(self) -> None: ...

    def dismiss_approval(self) -> None: ...
