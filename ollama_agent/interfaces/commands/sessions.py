"""Session-related commands shared by CLI and REPL interfaces."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ...agent import AgentRuntime
from ...agent.episodic_memory import (
    HistoryError,
    connect_history,
    load_thread_messages,
    read_session_timestamps,
    resolve_session_id,
    search_past_conversations_in_db,
)
from ...core.common import extract_text, is_pinned_skill_message
from ...i18n import _
from ...settings.paths import HISTORY_DB_PATH

_MAX_SNIPPET_LEN = 120
_BACKTICK_RUN_RE = re.compile(r"`+")


def is_current(thread_id: str, current_thread_id: str) -> bool:
    """Return whether *thread_id* matches the active session ID exactly."""
    return bool(thread_id) and thread_id == current_thread_id


def new_session(runtime: AgentRuntime) -> str:
    """Start a new session by generating and assigning a new thread ID."""
    new_id = str(uuid.uuid4())[:8]
    runtime.thread_id = new_id
    runtime.last_context_tokens = 0
    runtime.reset_session_approvals()
    return new_id


def get_available_sessions(db_path: Path = HISTORY_DB_PATH) -> list[dict[str, Any]]:
    """Retrieve unique sessions stored in the SQLite history database with timestamps and step counts."""
    if not db_path.exists():
        return []

    try:
        with connect_history(db_path) as conn:
            cursor = conn.cursor()
            timestamps = dict(read_session_timestamps(cursor))
            cursor.execute(
                "SELECT thread_id, COUNT(*) as steps FROM checkpoints "
                "WHERE checkpoint_ns = '' GROUP BY thread_id ORDER BY MAX(rowid) DESC"
            )
            rows = cursor.fetchall()
            return [
                {
                    "thread_id": row[0],
                    "steps": row[1],
                    "timestamp": timestamps.get(row[0], "-"),
                }
                for row in rows
            ]
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise HistoryError(_("Failed to read history database {db_path}: {e}", db_path=db_path, e=exc)) from exc


def list_sessions(
    console: Console,
    db_path: Path = HISTORY_DB_PATH,
    current_thread_id: str = "",
) -> None:
    """List available chat sessions with step counts, timestamps, and current session indicator."""
    sessions = get_available_sessions(db_path)
    if not sessions:
        console.print(f"[yellow]{_('No saved sessions found in history.')}[/yellow]")
        return

    table = Table(title=_("Saved Sessions"), box=box.ROUNDED, header_style="bold cyan")
    table.add_column(_("Session ID"), style="bold", no_wrap=True)
    table.add_column(_("Date / Time"), style="cyan", no_wrap=True)
    table.add_column(_("Steps"), justify="right", style="dim", no_wrap=True)
    table.add_column(_("Status"), justify="left", no_wrap=True)

    for s in sessions:
        tid = s["thread_id"]
        ts = s["timestamp"]
        steps = str(s["steps"])
        is_current_session = is_current(tid, current_thread_id)
        marker = f"[green]◀ {_('current')}[/green]" if is_current_session else ""
        table.add_row(escape(tid), escape(ts), steps, marker)

    console.print(table)
    console.print(f"[dim]{_('Use /session resume <id> to switch to a previous session.')}[/dim]")


def _resolve_or_report_session(
    console: Console,
    target_id: str,
    sessions: list[dict[str, Any]],
) -> str | None:
    """Resolve *target_id* against *sessions* or print an error for missing/ambiguous IDs."""
    resolved, err = resolve_session_id(target_id, (str(s["thread_id"]) for s in sessions))
    if resolved is None:
        console.print(f"[red]{escape(err)}[/red]")
    return resolved


def resume_session(
    console: Console,
    target_id: str,
    db_path: Path = HISTORY_DB_PATH,
) -> str | None:
    """Resume a previous session by thread ID or prefix."""
    sessions = get_available_sessions(db_path)
    if not sessions:
        console.print(f"[red]{_('No sessions available to resume.')}[/red]")
        return None

    return _resolve_or_report_session(console, target_id, sessions)


def delete_session(
    console: Console,
    target_id: str,
    db_path: Path = HISTORY_DB_PATH,
) -> str | None:
    """Delete a session from the SQLite checkpoint database, returning the deleted thread ID."""
    sessions = get_available_sessions(db_path)
    resolved = _resolve_or_report_session(console, target_id, sessions)
    if resolved is None:
        return None

    try:
        with connect_history(db_path, read_only=False) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM checkpoints WHERE thread_id = ?", (resolved,))
            cursor.execute("DELETE FROM writes WHERE thread_id = ?", (resolved,))
            conn.commit()
        deleted_msg = _("Deleted session: {resolved}", resolved=resolved)
        console.print(f"[green]✓ {escape(deleted_msg)}[/green]")
    except (sqlite3.Error, OSError, HistoryError) as exc:
        failed_msg = _("Failed to delete session '{resolved}': {exc}", resolved=resolved, exc=exc)
        console.print(f"[red]{escape(failed_msg)}[/red]")
        return None
    else:
        return resolved


def _markdown_fence(text: str) -> str:
    """Return a backtick fence strictly longer than any backtick run in *text* (min 3)."""
    longest = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(text)), default=0)
    return "`" * max(3, longest + 1)


def _format_assistant_message(msg: Any, content: str, asst_label: str) -> list[str]:  # noqa: ANN401
    lines: list[str] = [f"## 🤖 {asst_label}", ""]
    if content:
        lines.extend([content, ""])
    for tc in msg.tool_calls:
        tool_call_hdr = _("Tool: {name}", name=tc["name"])
        tc_args = tc["args"]
        args_str = json.dumps(tc_args, indent=2, ensure_ascii=False) if isinstance(tc_args, dict) else str(tc_args)
        fence = _markdown_fence(args_str)
        lines.extend([f"### ⚙ {tool_call_hdr}", f"{fence}json", args_str, fence, ""])
    return lines


def _format_exported_messages(messages: list[Any], export_title: str) -> list[str]:
    user_label = _("User")
    asst_label = _("Assistant")

    lines: list[str] = [
        f"# {export_title}",
        "",
    ]

    for msg in messages:
        if is_pinned_skill_message(msg):
            continue
        role = msg.type
        content = extract_text(msg.content)

        if role in ("human", "user"):
            lines.extend([f"## 👤 {user_label}", "", content, ""])
        elif role in ("ai", "assistant"):
            lines.extend(_format_assistant_message(msg, content, asst_label))
        elif role == "tool":
            name = msg.name
            tool_hdr = _("Tool: {name}", name=name)
            fence = _markdown_fence(content)
            lines.extend([f"### ⚙ {tool_hdr}", fence, content, fence, ""])

    return lines


def _write_export_file(target_file: Path, content: str) -> None:
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(content, encoding="utf-8")


async def export_session(
    console: Console,
    runtime: AgentRuntime | None,
    target_id: str,
    output_path: str | None = None,
    db_path: Path = HISTORY_DB_PATH,
) -> Path | None:
    """Export conversation messages from a session to a Markdown file."""
    clean_target = target_id.strip()
    if runtime is not None and runtime.stealth_mode and clean_target == runtime.thread_id:
        resolved = runtime.thread_id
        messages = await runtime.get_thread_messages(resolved)
    else:
        sessions = await asyncio.to_thread(get_available_sessions, db_path)
        resolved_id = _resolve_or_report_session(console, target_id, sessions)
        if resolved_id is None:
            return None
        resolved = resolved_id
        messages = await asyncio.to_thread(load_thread_messages, resolved, db_path)

    if not messages:
        no_msgs = _("No messages found for session '{resolved}'.", resolved=resolved)
        console.print(f"[yellow]{escape(no_msgs)}[/yellow]")
        return None

    export_title = _("Session Export: {resolved}", resolved=resolved)
    lines = _format_exported_messages(messages, export_title)

    target_file = Path(output_path).expanduser().resolve() if output_path else Path.cwd() / f"session_{resolved[:8]}.md"
    try:
        # mkdir must be inside the handler: a path whose parent cannot be created
        # raises OSError/PermissionError rather than propagating to the TUI.
        await asyncio.to_thread(_write_export_file, target_file, "\n".join(lines))
        exported_msg = _("Session exported to: {target_file}", target_file=target_file)
        console.print(f"[green]✓ {escape(exported_msg)}[/green]")
    except OSError as exc:
        failed_export = _("Failed to export session to {target_file}: {exc}", target_file=target_file, exc=exc)
        console.print(f"[red]{escape(failed_export)}[/red]")
        return None
    else:
        return target_file


def search_sessions(
    console: Console,
    query: str,
    db_path: Path = HISTORY_DB_PATH,
    current_thread_id: str = "",
) -> None:
    """Search chat sessions matching query keywords and display formatted results."""
    clean_query = query.strip()
    if not clean_query:
        console.print(f"[yellow]{_('Please provide a search query.')}[/yellow]")
        return

    results = search_past_conversations_in_db(
        query=clean_query,
        db_path=db_path,
        exclude_thread_id="",
        limit=10,
    )
    if not results:
        no_res = _("No sessions found matching '{query}'.", query=clean_query)
        console.print(f"[yellow]{escape(no_res)}[/yellow]")
        return

    table_title = escape(_("Search Results for '{query}'", query=clean_query))
    table = Table(title=table_title, box=box.ROUNDED, header_style="bold cyan")
    table.add_column(_("Session ID"), style="bold", no_wrap=True)
    table.add_column(_("Date / Time"), style="cyan", no_wrap=True)
    table.add_column(_("Score"), justify="right", style="dim", no_wrap=True)
    table.add_column(_("Snippet Preview"), justify="left")

    for item in results:
        tid = item["thread_id"]
        is_current_session = is_current(tid, current_thread_id)
        tid_display = f"{escape(tid[:8])}" + (f" [green]◀ {_('current')}[/green]" if is_current_session else "")
        ts_display = escape(item["formatted_date"])
        score_display = str(item["score"])
        cleaned_snippets = []
        for s in item["snippets"][:2]:
            single = " ".join(s.split())
            if len(single) > _MAX_SNIPPET_LEN:
                single = f"{single[: _MAX_SNIPPET_LEN - 3]}..."
            cleaned_snippets.append(escape(single))
        snippets_display = "\n".join(cleaned_snippets)
        table.add_row(tid_display, ts_display, score_display, snippets_display)

    console.print(table)
    console.print(f"[dim]{_('Use /session resume <id> to switch to a matched session.')}[/dim]")
