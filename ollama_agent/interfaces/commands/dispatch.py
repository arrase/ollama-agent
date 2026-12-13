"""Shared command dispatch helpers for CLI and REPL interfaces."""

from __future__ import annotations

import argparse
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rich.console import Console
from rich.markup import escape

from ...agent import AgentRuntime
from ...agent.episodic_memory import HistoryError
from ...core import ModelCapabilityError, ModelContextWindowError
from ...i18n import _
from ...mcp import MCPConfigError, list_mcp_servers, reload_mcp_servers
from ...rag import (
    RAGContext,
    RAGError,
    RAGManager,
    add_rag_directory,
    add_rag_file,
    create_rag_database,
    delete_rag_database,
    list_rag_databases,
    list_rag_files,
    load_rag_database,
    remove_rag_source,
    show_rag_status,
    unload_rag_database,
)
from ...settings import Settings
from ...skills import (
    SkillError,
    SkillManager,
    SkillsContext,
    create_skill,
    delete_skill,
    list_skills,
    show_skill,
)
from ...tasks import (
    TaskError,
    TasksContext,
    create_task,
    delete_task,
    list_tasks,
    parse_var_assignments,
    run_task,
)
from .agents import list_subagents
from .models import list_models, set_model
from .params import (
    set_context_window,
    set_effort,
    set_model_param,
    show_context_window,
    show_effort,
    show_model_params,
)
from .registry import (
    CMD_AGENTS,
    CMD_CONTEXT,
    CMD_EFFORT,
    CMD_MCP,
    CMD_MODEL,
    CMD_PARAMS,
    CMD_RAG,
    CMD_SESSION,
    CMD_SKILL,
    CMD_TASK,
)
from .sessions import (
    delete_session,
    export_session,
    list_sessions,
    search_sessions,
)

REPLHandler = Callable[[list[str]], object]
DOMAIN_ERRORS = (
    SkillError,
    TaskError,
    RAGError,
    HistoryError,
    MCPConfigError,
    ModelCapabilityError,
    ModelContextWindowError,
)
_MIN_SUBCMD_VALUE_ARGS = 2
_MIN_PARAMS_SET_ARGS = 3

_log = logging.getLogger(__name__)


async def safe_call(
    fn: Callable[..., Any],
    *args: Any,
    console: Console,
    **kwargs: Any,
) -> Any:  # noqa: ANN401
    """Call *fn*(*args, **kwargs), awaiting if necessary, and return its result.

    Domain errors carry the full user-facing message and are reported here
    exactly once; raisers print nothing themselves. Unexpected errors are also
    reported rather than propagated: a slash command must never take the TUI
    down with a traceback. Returns ``None`` when an error was caught.
    """
    try:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            return await result
    except DOMAIN_ERRORS as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return None
    # A command must never crash the caller.
    except Exception as exc:  # noqa: BLE001
        _log.exception("Unhandled error in command %r", fn.__name__)
        console.print(f"[red]{escape(_('Command failed: {exc}', exc=exc))}[/red]")
        return None
    else:
        return result


async def _dispatch_task_cli(args: argparse.Namespace, console: Console, settings: Settings) -> None:
    task_ctx = TasksContext(console=console, settings=settings)
    sub = args.subcommand
    if sub == "list":
        list_tasks(task_ctx)
    elif sub == "delete":
        delete_task(task_ctx, args.task_id)
    elif sub == "create":
        create_task(
            task_ctx,
            args.task_id,
            title=args.title,
            prompt=args.task_prompt,
            model=args.task_model,
            reasoning_effort=args.task_effort,
            force=args.force,
        )
    elif sub == "run":
        raw_vars = list(args.vars) + list(args.flag_vars)
        variables = parse_var_assignments(raw_vars)
        await run_task(
            task_ctx,
            args.task_id,
            variables=variables,
            yolo=args.yolo,
            stealth=args.stealth,
            rag=args.rag,
            preserve_model=bool(args.model),
            preserve_effort=bool(args.effort),
        )


async def _dispatch_rag_cli(args: argparse.Namespace, console: Console, settings: Settings) -> bool | None:
    rag_manager = RAGManager(settings.rag)
    rag_ctx = RAGContext(console=console, rag_manager=rag_manager)
    try:
        sub = args.subcommand
        if sub == "list":
            await list_rag_databases(rag_ctx)
        elif sub == "create":
            await create_rag_database(rag_ctx, args.name)
        elif sub == "delete":
            await delete_rag_database(rag_ctx, args.name)
        elif sub == "add":
            if args.prune and not args.dir:
                raise RAGError(_("--prune requires --dir."))
            await load_rag_database(rag_ctx, args.database)
            if args.dir:
                return await add_rag_directory(rag_ctx, args.path, prune=args.prune)
            await add_rag_file(rag_ctx, args.path)
        elif sub == "files":
            await load_rag_database(rag_ctx, args.database)
            await list_rag_files(rag_ctx)
        elif sub == "remove":
            await load_rag_database(rag_ctx, args.database)
            await remove_rag_source(rag_ctx, args.path)
    finally:
        await rag_manager.aclose()
    return None


def _dispatch_skill_cli(args: argparse.Namespace, console: Console) -> None:
    skills_ctx = SkillsContext(console=console, skill_manager=SkillManager())
    sub = args.subcommand
    if sub == "list":
        list_skills(skills_ctx)
    elif sub == "show":
        show_skill(skills_ctx, args.name)
    elif sub == "delete":
        delete_skill(skills_ctx, args.name)
    elif sub == "create":
        create_skill(
            skills_ctx,
            args.name,
            description=args.description,
            instructions=args.instructions,
            force=args.force,
        )


async def _dispatch_session_cli(args: argparse.Namespace, console: Console) -> bool | None:
    sub = args.subcommand
    if sub == "list":
        list_sessions(console)
        return None
    if sub == "search":
        search_sessions(console, args.query)
        return None
    if sub == "delete":
        return delete_session(console, args.session_id) is not None
    if sub == "export":
        return (await export_session(console, None, args.session_id, output_path=args.output)) is not None
    return None


async def dispatch_cli_subcommand(
    args: argparse.Namespace,
    console: Console,
    settings: Settings,
) -> bool | None:
    """Execute a parsed CLI subcommand, lazily creating only the context it needs."""
    cmd = args.command
    if cmd == "task":
        await _dispatch_task_cli(args, console, settings)
    elif cmd == "rag":
        return await _dispatch_rag_cli(args, console, settings)
    elif cmd == "skill":
        _dispatch_skill_cli(args, console)
    elif cmd == "session":
        return await _dispatch_session_cli(args, console)
    elif cmd == "mcp":
        await list_mcp_servers(console, settings=settings)
    elif cmd == "agents":
        list_subagents(console, settings=settings)
    return None


@dataclass(slots=True)
class REPLEnvironment:
    runtime: AgentRuntime
    task_ctx: TasksContext
    skills_ctx: SkillsContext
    get_rag_ctx: Callable[[], RAGContext]
    console: Console

    # ── Argument-parsing helpers ─────────────────────────────────────────
    # Every handler follows the same "missing argument" / "unknown subcommand"
    # shape; centralising it keeps user-supplied text escaped exactly once.

    def _error(self, message: str) -> None:
        """Report a usage or unrecognised-subcommand error, escaping *message*."""
        self.console.print(f"[red]{escape(message)}[/red]")

    def _require_arg(self, args: list[str], index: int, usage: str) -> str | None:
        """Return ``args[index]`` or report *usage* (a full "Usage: ..." line) when absent."""
        if len(args) <= index:
            self._error(usage)
            return None
        return args[index]

    def _dispatch_switch(
        self,
        args: list[str],
        *,
        usage: str,
        on_show: Callable[[], object],
        on_switch: Callable[[str], object],
    ) -> object:
        if not args:
            return on_show()
        sub = args[0].lower()
        if sub == "list":
            return on_show()
        if sub == "set":
            val = self._require_arg(args, 1, usage)
            return on_switch(val) if val is not None else None
        if len(args) == 1:
            return on_switch(args[0])
        self._error(usage)
        return None

    # ── Handlers ─────────────────────────────────────────────────────────

    def handle_agents(self, args: list[str]) -> object:
        if not args or args[0].lower() == "list":
            list_subagents(self.console, settings=self.runtime.settings)
            return None
        self._error(_("Unknown agents subcommand '{sub}'. Usage: /agents [list]", sub=args[0]))
        return None

    def handle_mcp(self, args: list[str]) -> object:
        sub = args[0].lower() if args else "list"
        if sub in ("list", "status"):
            return list_mcp_servers(self.console, settings=self.runtime.settings)
        if sub == "reload":
            return reload_mcp_servers(self.console, lambda: self.runtime.reload(refresh_subagents=True))
        self._error(_("Unknown mcp subcommand '{sub}'. Usage: /mcp [list | reload]", sub=args[0]))
        return None

    def handle_model(self, args: list[str]) -> object:
        return self._dispatch_switch(
            args,
            usage=_("Usage: /model [list | set <model>]"),
            on_show=lambda: list_models(
                self.console,
                self.runtime.settings.model.name,
                self.runtime.settings.model.base_url,
            ),
            on_switch=lambda model_name: set_model(self.console, model_name, runtime=self.runtime),
        )

    def handle_effort(self, args: list[str]) -> object:
        return self._dispatch_switch(
            args,
            usage=_("Usage: /effort [list | set <level>]"),
            on_show=lambda: show_effort(self.console, self.runtime),
            on_switch=lambda effort: set_effort(self.console, effort, runtime=self.runtime),
        )

    def handle_context(self, args: list[str]) -> object:
        return self._dispatch_switch(
            args,
            usage=_("Usage: /context [list | set <size>]"),
            on_show=lambda: show_context_window(self.console, self.runtime),
            on_switch=lambda size: set_context_window(self.console, size, runtime=self.runtime),
        )

    def handle_params(self, args: list[str]) -> object:
        sub = args[0].lower() if args else "list"
        if sub == "list":
            show_model_params(self.console, self.runtime)
            return None
        if sub == "set":
            if len(args) < _MIN_PARAMS_SET_ARGS:
                self.console.print(
                    f"[red]{escape(_('Usage: /params set <parameter> <value>'))}[/red]\n"
                    f"[dim]{escape(_('Example: /params set temperature 0.7'))}[/dim]"
                )
                return None
            return set_model_param(self.console, args[1], args[2], runtime=self.runtime)
        self._error(_("Usage: /params [list | set <parameter> <value>]"))
        return None

    def handle_task(self, args: list[str]) -> object:
        sub = args[0].lower() if args else "list"
        if sub == "list":
            list_tasks(self.task_ctx)
            return None
        if sub == "delete":
            task_id = self._require_arg(args, 1, _("Usage: /task delete <id>"))
            if task_id is not None:
                delete_task(self.task_ctx, task_id)
            return None
        self._error(
            _("Unknown task subcommand '{sub}'. Usage: /task [list | create | run <id> | delete <id>]", sub=args[0])
        )
        return None

    def handle_skill(self, args: list[str]) -> object:
        sub = args[0].lower() if args else "list"
        if sub == "list":
            list_skills(self.skills_ctx)
            return None
        if sub in ("show", "delete"):
            usage = _("Usage: /skill show <name>") if sub == "show" else _("Usage: /skill delete <name>")
            name = self._require_arg(args, 1, usage)
            if name is None:
                return None
            if sub == "show":
                show_skill(self.skills_ctx, name)
            else:
                delete_skill(self.skills_ctx, name)
            return None
        self._error(
            _(
                "Unknown skill subcommand '{sub}'. Usage: /skill [list | show <name> | create | delete <name>]",
                sub=args[0],
            )
        )
        return None

    def _handle_rag_add(self, sub_args: list[str]) -> object:
        # Flags (--dir, --prune) are accepted in any position. Quote-stripping the
        # joined path is deliberately avoided so paths containing quotes pass verbatim.
        is_dir = False
        is_prune = False
        paths: list[str] = []
        for arg in sub_args:
            if arg == "--dir":
                is_dir = True
            elif arg == "--prune":
                is_prune = True
            elif arg.startswith("-"):
                self._error(_("Usage: /rag add <path> [--dir [--prune]]"))
                return None
            else:
                paths.append(arg)
        if not paths:
            self._error(_("Usage: /rag add <path> [--dir [--prune]]"))
            return None
        if is_prune and not is_dir:
            self._error(_("Usage: /rag add <path> --dir --prune"))
            return None
        target_path = " ".join(paths)
        if is_dir:
            return add_rag_directory(self.get_rag_ctx(), target_path, prune=is_prune)
        return add_rag_file(self.get_rag_ctx(), target_path)

    def handle_rag(self, args: list[str]) -> object:
        sub = args[0].lower() if args else "status"
        no_arg_handlers: dict[str, Callable[[RAGContext], object]] = {
            "status": show_rag_status,
            "list": list_rag_databases,
            "unload": unload_rag_database,
            "files": list_rag_files,
        }
        if (no_arg_fn := no_arg_handlers.get(sub)) is not None:
            return no_arg_fn(self.get_rag_ctx())

        named_handlers: dict[str, tuple[Callable[[RAGContext, str], object], str]] = {
            "create": (create_rag_database, _("Usage: /rag create <name>")),
            "delete": (delete_rag_database, _("Usage: /rag delete <name>")),
            "load": (load_rag_database, _("Usage: /rag load <name>")),
        }
        if (named := named_handlers.get(sub)) is not None:
            name = self._require_arg(args, 1, named[1])
            return named[0](self.get_rag_ctx(), name) if name is not None else None

        if sub == "add":
            return self._handle_rag_add(args[1:])
        if sub == "remove":
            if len(args) < _MIN_SUBCMD_VALUE_ARGS:
                self._error(_("Usage: /rag remove <path>"))
                return None
            return remove_rag_source(self.get_rag_ctx(), " ".join(args[1:]))

        self._error(
            _(
                "Unknown rag subcommand '{sub}'. "
                "Usage: /rag [status | list | create | delete | load | unload | add | files | remove]",
                sub=args[0],
            )
        )
        return None

    def handle_session(self, args: list[str]) -> object:
        sub = args[0].lower() if args else "list"
        if sub == "list":
            list_sessions(self.console, current_thread_id=self.runtime.thread_id)
            return None
        if sub == "search":
            if len(args) < _MIN_SUBCMD_VALUE_ARGS:
                self._error(_("Usage: /session search <query>"))
                return None
            search_sessions(
                self.console,
                " ".join(args[1:]),
                current_thread_id=self.runtime.thread_id,
            )
            return None
        if sub == "delete":
            session_id = self._require_arg(args, 1, _("Usage: /session delete <session_id>"))
            if session_id is None:
                return None
            return delete_session(self.console, session_id)
        self._error(
            _(
                "Unknown session subcommand '{sub}'. "
                "Usage: /session [list | new | resume <id> | search <query> | delete <id> | export <id>]",
                sub=args[0],
            )
        )
        return None


def build_repl_handlers(env: REPLEnvironment) -> dict[str, REPLHandler]:
    """Build the REPL command registry for unified slash commands.

    Only commands not intercepted inline by the TUI app are registered
    (/exit, /quit, /yolo, /stealth, /queue, /clear, /new,
    /session new|resume|switch|export, /task create|run, and /skill create
    are handled directly by the TUI).
    """
    return {
        CMD_SESSION: env.handle_session,
        CMD_MODEL: env.handle_model,
        CMD_EFFORT: env.handle_effort,
        CMD_CONTEXT: env.handle_context,
        CMD_PARAMS: env.handle_params,
        CMD_TASK: env.handle_task,
        CMD_SKILL: env.handle_skill,
        CMD_RAG: env.handle_rag,
        CMD_MCP: env.handle_mcp,
        CMD_AGENTS: env.handle_agents,
    }
