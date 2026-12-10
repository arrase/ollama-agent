"""Shared task management commands used by CLI and REPL."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jinja2.exceptions import TemplateError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ..agent import AgentRuntime
from ..core import DEFAULT_REASONING_EFFORT, check_ollama_version, require_text, resolve_from_matches
from ..i18n import _
from ..rag import open_rag_session
from ..settings import Settings
from ..streaming import run_non_interactive
from .manager import Task, TaskManager


class TaskError(RuntimeError):
    """Base exception for task command failures."""


@dataclass
class TasksContext:
    """Holds shared resources for task-related commands."""

    console: Console = field(default_factory=Console)
    task_manager: TaskManager = field(default_factory=TaskManager)
    settings: Settings = field(default_factory=Settings)

    def resolve_task(self, task_id: str) -> tuple[str, Task]:
        return resolve_from_matches(
            self.task_manager.find_matches,
            task_id,
            label=_("Task"),
            error=TaskError,
        )


def build_task_creator_prompt(sub_args: Sequence[str]) -> str:
    """Build the system instruction prompt for guided interactive task creation."""
    info = " ".join(sub_args).strip()
    if info:
        return (
            f"[System Instruction: The user executed '/task create {info}'. "
            "Use your 'task-creator' instructions to guide the user or draft the task, "
            "generate a clear and self-contained YAML task file, and save it in /tasks/<task_id>.yaml.]"
        )
    return (
        "[System Instruction: The user executed '/task create'. "
        "Use your 'task-creator' instructions to ask what repeatable workflow or prompt "
        "they want to save as a task, and guide them through creating it in /tasks/<task_id>.yaml.]"
    )


def parse_var_assignments(args: list[str]) -> dict[str, str]:
    """Parse 'key=value' argument strings into a dictionary."""
    result: dict[str, str] = {}
    for item in args:
        if "=" not in item:
            raise TaskError(_("Invalid variable assignment '{item}'. Expected 'key=value'.", item=item))
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise TaskError(_("Invalid variable assignment '{item}'. Expected 'key=value'.", item=item))
        result[key] = value
    return result


def apply_task_settings(
    settings: Settings,
    task: Task,
    *,
    preserve_model: bool = False,
    preserve_effort: bool = False,
) -> Callable[[], None]:
    """Apply the task's model and reasoning effort onto *settings* and return a restore callback."""
    model_cfg = settings.model
    orig_name, orig_effort = model_cfg.name, model_cfg.reasoning_effort
    if not preserve_model:
        model_cfg.name = task.model
    if not preserve_effort:
        model_cfg.reasoning_effort = task.reasoning_effort

    def _restore() -> None:
        model_cfg.name = orig_name
        model_cfg.reasoning_effort = orig_effort

    return _restore


def list_tasks(ctx: TasksContext) -> None:
    if not (tasks := ctx.task_manager.list_all()):
        ctx.console.print(f"[yellow]{_('No tasks found.')}[/yellow]")
        return
    table = Table(title=_("Saved Tasks"), show_header=True, header_style="bold magenta")
    for col, style in [
        (_("ID"), "cyan"),
        (_("Title"), "green"),
        (_("Model"), "blue"),
        (_("Effort"), "yellow"),
    ]:
        table.add_column(col, style=style)
    for tid, t in tasks:
        table.add_row(escape(tid), escape(t.title), escape(t.model), escape(t.reasoning_effort))
    ctx.console.print(table)


def prepare_task_run(
    ctx: TasksContext,
    task_id: str,
    variables: Mapping[str, Any] | None = None,
) -> tuple[str, Task, str]:
    """Resolve *task_id* and render its prompt template with *variables*."""
    tid, task = ctx.resolve_task(task_id)
    try:
        rendered_prompt = task.render(variables)
    except (ValueError, TypeError, TemplateError) as exc:
        raise TaskError(str(exc)) from exc
    return tid, task, rendered_prompt


async def run_task(
    ctx: TasksContext,
    task_id: str,
    *,
    variables: Mapping[str, Any] | None = None,
    yolo: bool = False,
    stealth: bool = False,
    rag: str | None = None,
    preserve_model: bool = False,
    preserve_effort: bool = False,
) -> None:
    tid, t, rendered_prompt = prepare_task_run(ctx, task_id, variables)
    await asyncio.to_thread(check_ollama_version, ctx.settings.model.base_url)
    model_settings = ctx.settings.model
    restore_settings = apply_task_settings(
        ctx.settings,
        t,
        preserve_model=preserve_model,
        preserve_effort=preserve_effort,
    )
    try:
        ctx.console.print(
            _(
                "Executing: {title} ({tid})\nPrompt: {prompt}\nModel: {model} | Effort: {effort}",
                title=escape(t.title),
                tid=escape(tid),
                prompt=escape(rendered_prompt),
                model=escape(model_settings.name),
                effort=escape(model_settings.reasoning_effort),
            )
        )
        runtime = AgentRuntime(
            settings=ctx.settings,
            yolo_mode=yolo,
            stealth_mode=stealth,
            interactive=sys.stdin.isatty(),
        )
        async with contextlib.AsyncExitStack() as stack:
            await stack.enter_async_context(runtime)
            if rag:
                await stack.enter_async_context(open_rag_session(ctx.settings, rag, console=ctx.console))
            if not await run_non_interactive(runtime, rendered_prompt, console=ctx.console):
                raise TaskError(_("Task execution failed: {tid}", tid=tid))
    finally:
        restore_settings()


def delete_task(ctx: TasksContext, task_id: str) -> None:
    tid, t = ctx.resolve_task(task_id)
    ctx.task_manager.delete(tid)
    ctx.console.print(f"[green]✓ {_('Task deleted: {title} ({tid})', title=escape(t.title), tid=escape(tid))}[/green]")


def create_task(
    ctx: TasksContext,
    task_id: str,
    *,
    title: str,
    prompt: str,
    model: str,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    force: bool = False,
) -> None:
    title = require_text(title, _("Title"), TaskError)
    prompt_text = require_text(prompt, _("Prompt"), TaskError)
    model_name = require_text(model, _("Model"), TaskError)
    try:
        task = Task(title, prompt_text, model_name, reasoning_effort=reasoning_effort)
        saved_id = ctx.task_manager.save(task_id, task, overwrite=force)
    except FileExistsError as exc:
        raise TaskError(_("Task already exists: {task_id} (use --force to overwrite)", task_id=task_id)) from exc
    except ValueError as e:
        raise TaskError(str(e)) from e
    ctx.console.print(
        f"[green]✓ {_('Task created: {title} ({task_id})', title=escape(task.title), task_id=escape(saved_id))}[/green]"
    )
