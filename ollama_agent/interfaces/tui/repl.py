"""Read-Eval-Print Loop controller for the interactive TUI."""

from __future__ import annotations

from collections import deque
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from ...agent import AgentRuntime
from ...agent.builtin_tools import set_rag_manager
from ...core import shorten
from ...i18n import _
from ...rag import RAGContext, RAGManager, load_rag_database
from ...skills import SkillsContext
from ...tasks import TasksContext
from ..commands.dispatch import REPLEnvironment, REPLHandler, build_repl_handlers
from ..commands.sessions import new_session
from .app import OllamaAgentApp
from .protocols import TUIAppProtocol
from .theme import ACCENT_EMERALD, ACCENT_SKY, ACCENT_STEALTH
from .widgets.system import format_queue_line

_MIN_QUEUE_RM_ARGS = 2


def _parse_toggle_arg(args: list[str], *, current: bool, usage: str) -> tuple[bool | None, str]:
    if not args:
        return not current, ""
    val = args[0].lower()
    if val in ("on", "true", "yes", "1"):
        return True, ""
    if val in ("off", "false", "no", "0"):
        return False, ""
    return None, f"[red]{escape(usage)}[/red]"


def _format_queue_rm(queue: deque[str], pos_str: str) -> str:
    if not queue:
        return f"[dim]{escape(_('Prompt queue is empty.'))}[/dim]"
    raw_pos = pos_str.lstrip("#")
    if not (raw_pos.isascii() and raw_pos.isdigit()):
        msg = _("Invalid queue position '{pos}'. Usage: /queue rm <position>", pos=raw_pos)
        return f"[red]{escape(msg)}[/red]"
    pos = int(raw_pos)
    if pos < 1 or pos > len(queue):
        err = _(
            "Queue position {pos} out of range (queue has {count} items).",
            pos=pos,
            count=len(queue),
        )
        return f"[red]{escape(err)}[/red]"
    item = queue[pos - 1]
    del queue[pos - 1]
    msg = _("Removed #{pos} from prompt queue: {text}", pos=pos, text=shorten(item))
    return f"[bold {ACCENT_EMERALD}]✓ {escape(msg)}[/bold {ACCENT_EMERALD}]"


def _format_queue_cmd(queue: deque[str], args: list[str]) -> str:
    if not args or args[0] == "list":
        if not queue:
            return f"[dim]{escape(_('Prompt queue is empty.'))}[/dim]"
        header = f"[bold {ACCENT_SKY}]{escape(_('Queued prompts ({count}):', count=len(queue)))}[/bold {ACCENT_SKY}]"
        lines = [header, *(format_queue_line(i, item) for i, item in enumerate(queue, 1))]
        return "\n".join(lines)
    if args[0] == "clear":
        count = len(queue)
        queue.clear()
        msg = _("Prompt queue cleared ({count} removed).", count=count)
        return f"[bold {ACCENT_EMERALD}]✓ {escape(msg)}[/bold {ACCENT_EMERALD}]"
    if args[0] in ("rm", "remove", "delete"):
        if len(args) < _MIN_QUEUE_RM_ARGS:
            return f"[red]{escape(_('Usage: /queue rm <position>'))}[/red]"
        return _format_queue_rm(queue, args[1])
    err_msg = _("Unknown queue subcommand '{sub}'. Usage: /queue [clear | rm <position>]", sub=args[0])
    return f"[red]{escape(err_msg)}[/red]"


class OllamaREPL:
    """Read-Eval-Print Loop for interacting with the Ollama Agent."""

    def __init__(
        self,
        runtime: AgentRuntime,
        rag_database: str | None = None,
    ) -> None:
        self.runtime = runtime
        self.console = Console(force_terminal=True, color_system="truecolor")
        self.task_ctx = TasksContext(console=self.console, settings=self.runtime.settings)
        self.skills_ctx = SkillsContext(console=self.console)
        self._initial_rag_database = rag_database
        self._rag_ctx: RAGContext | None = None
        self.app: TUIAppProtocol

    @property
    def active_rag_database(self) -> str | None:
        """Return the currently loaded RAG database name, if any."""
        return self._rag_ctx.rag_manager.current_database if self._rag_ctx else None

    def list_rag_database_names(self) -> list[str]:
        """List existing RAG database directories without creating directories or registering global state."""
        if self._rag_ctx is not None:
            return self._rag_ctx.rag_manager.list_database_names()
        rag_dir = Path(self.runtime.settings.rag.rag_dir).expanduser().resolve()
        if not rag_dir.is_dir():
            return []
        return sorted(path.name for path in rag_dir.iterdir() if path.is_dir())

    def _get_rag_ctx(self, console: Console | None = None) -> RAGContext:
        if self._rag_ctx is None:
            mgr = RAGManager(self.runtime.settings.rag)
            self._rag_ctx = RAGContext(console=self.console, rag_manager=mgr)
            set_rag_manager(mgr)
        if console is None or console is self._rag_ctx.console:
            return self._rag_ctx
        return RAGContext(console=console, rag_manager=self._rag_ctx.rag_manager)

    def get_commands(self, console: Console | None = None) -> dict[str, REPLHandler]:
        """Build REPL command handlers bound to *console* without duplicating managers."""
        target = console or self.console
        task_ctx = (
            self.task_ctx
            if target is self.task_ctx.console
            else TasksContext(console=target, task_manager=self.task_ctx.task_manager, settings=self.runtime.settings)
        )
        skills_ctx = (
            self.skills_ctx
            if target is self.skills_ctx.console
            else SkillsContext(console=target, skill_manager=self.skills_ctx.skill_manager)
        )
        env = REPLEnvironment(
            runtime=self.runtime,
            task_ctx=task_ctx,
            skills_ctx=skills_ctx,
            get_rag_ctx=lambda: self._get_rag_ctx(target),
            console=target,
            handle_yolo=lambda args: target.print(self.apply_yolo(args)),
            handle_stealth=lambda args: self._run_stealth_on_console(args, target),
            handle_queue=lambda args: target.print(self.apply_queue(args)),
        )
        return build_repl_handlers(env)

    _get_commands = get_commands

    async def cleanup(self) -> None:
        if self._rag_ctx:
            set_rag_manager(None)
            await self._rag_ctx.rag_manager.aclose()
        await self.runtime.aclose()

    async def run(self) -> None:
        try:
            if self._initial_rag_database:
                rag_ctx = self._get_rag_ctx()
                load_rag_database(rag_ctx, self._initial_rag_database)

            app = OllamaAgentApp(self)
            await app.run_async()
        except KeyboardInterrupt:
            # Surface the conventional SIGINT exit code instead of exiting 0.
            raise SystemExit(130) from None
        finally:
            await self.cleanup()

    def start_new_session(self) -> str:
        """Start a fresh chat thread and update the runtime thread ID."""
        self.runtime.thread_id = new_session(self.runtime)
        return self.runtime.thread_id

    _handle_new_session = start_new_session

    def apply_yolo(self, args: list[str]) -> str:
        """Toggle or explicitly set YOLO mode, returning Rich markup feedback."""
        new_val, err = _parse_toggle_arg(args, current=self.runtime.yolo_mode, usage=_("Usage: /yolo [on|off]"))
        if new_val is None:
            return err
        self.runtime.yolo_mode = new_val
        status = _("on") if self.runtime.yolo_mode else _("off")
        color = "red" if self.runtime.yolo_mode else "green"
        msg = _("YOLO mode is now {status}", status=status)
        return f"[bold {color}]{escape(msg)}[/bold {color}]"

    async def apply_stealth(self, args: list[str]) -> str:
        """Toggle or explicitly set stealth mode, reloading the runtime and returning Rich markup."""
        new_val, err = _parse_toggle_arg(args, current=self.runtime.stealth_mode, usage=_("Usage: /stealth [on|off]"))
        if new_val is None:
            return err
        self.runtime.stealth_mode = new_val
        await self.runtime.reload()

        status = _("on") if self.runtime.stealth_mode else _("off")
        color = ACCENT_STEALTH if self.runtime.stealth_mode else "green"
        desc = (
            _("chat history will not be saved to SQLite")
            if self.runtime.stealth_mode
            else _("chat history will be saved to SQLite")
        )
        msg = _("Stealth mode is now {status} ({desc})", status=status, desc=desc)
        return f"[bold {color}]{escape(msg)}[/bold {color}]"

    def apply_queue(self, args: list[str]) -> str:
        """Execute a ``/queue`` subcommand against the app queue and return Rich markup."""
        return _format_queue_cmd(self.app.prompt_queue, args)

    async def _run_stealth_on_console(self, args: list[str], console: Console) -> None:
        console.print(await self.apply_stealth(args))

    def _handle_yolo_cmd(self, args: list[str]) -> None:
        self.console.print(self.apply_yolo(args))

    async def _handle_stealth_cmd(self, args: list[str]) -> None:
        self.console.print(await self.apply_stealth(args))

    def _handle_queue_rm(self, queue: deque[str], pos_str: str) -> None:
        self.console.print(_format_queue_rm(queue, pos_str))

    def _handle_queue_cmd(self, args: list[str]) -> None:
        self.console.print(_format_queue_cmd(self.app.prompt_queue, args))
