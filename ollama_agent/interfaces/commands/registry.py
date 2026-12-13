"""Canonical slash-command metadata shared across dispatch, TUI commands, and completion."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType

from ...i18n import _, get_locale

CMD_MODEL = "/model"
CMD_EFFORT = "/effort"
CMD_CONTEXT = "/context"
CMD_PARAMS = "/params"
CMD_SESSION = "/session"
CMD_TASK = "/task"
CMD_SKILL = "/skill"
CMD_RAG = "/rag"
CMD_MCP = "/mcp"
CMD_AGENTS = "/agents"
CMD_QUEUE = "/queue"
CMD_YOLO = "/yolo"
CMD_STEALTH = "/stealth"
CMD_NEW = "/new"
CMD_CLEAR = "/clear"
CMD_EXIT = "/exit"
CMD_QUIT = "/quit"

NO_ARG_COMMANDS: frozenset[str] = frozenset({CMD_CLEAR, CMD_NEW, CMD_EXIT, CMD_QUIT})

IMMEDIATE_COMMANDS: frozenset[tuple[str, str]] = frozenset(
    {
        (CMD_EXIT, "*"),
        (CMD_QUIT, "*"),
        (CMD_QUEUE, "*"),
        (CMD_YOLO, "*"),
        (CMD_MODEL, ""),
        (CMD_MODEL, "list"),
        (CMD_EFFORT, ""),
        (CMD_EFFORT, "list"),
        (CMD_CONTEXT, ""),
        (CMD_CONTEXT, "list"),
        (CMD_PARAMS, ""),
        (CMD_PARAMS, "list"),
        (CMD_SESSION, ""),
        (CMD_SESSION, "list"),
        (CMD_SESSION, "search"),
        (CMD_SESSION, "export"),
        (CMD_TASK, ""),
        (CMD_TASK, "list"),
        (CMD_TASK, "delete"),
        (CMD_SKILL, ""),
        (CMD_SKILL, "list"),
        (CMD_SKILL, "show"),
        (CMD_SKILL, "delete"),
        (CMD_RAG, ""),
        (CMD_RAG, "status"),
        (CMD_RAG, "list"),
        (CMD_RAG, "create"),
        (CMD_RAG, "files"),
        (CMD_MCP, ""),
        (CMD_MCP, "list"),
        (CMD_MCP, "status"),
        (CMD_AGENTS, ""),
        (CMD_AGENTS, "list"),
    }
)


def is_immediate_command(cmd_line: str) -> bool:
    """Return True when *cmd_line* may run immediately while a generation is active."""
    parts = cmd_line.split()
    if not parts:
        return False
    cmd = parts[0].lower()
    sub = parts[1].lower() if len(parts) > 1 else ""
    return (cmd, "*") in IMMEDIATE_COMMANDS or (cmd, sub) in IMMEDIATE_COMMANDS


@lru_cache(maxsize=4)
def _build_root_commands(_locale: str) -> tuple[tuple[str, str], ...]:
    return (
        (CMD_MODEL, _("Manage models")),
        (CMD_EFFORT, _("Show or set reasoning/thinking effort")),
        (CMD_CONTEXT, _("Show or set context window size (num_ctx)")),
        (CMD_PARAMS, _("Manage model sampling parameters")),
        (CMD_SESSION, _("Manage chat sessions")),
        (CMD_TASK, _("Manage saved tasks")),
        (CMD_SKILL, _("Manage skills")),
        (CMD_RAG, _("Manage RAG databases")),
        (CMD_MCP, _("Manage and check MCP servers")),
        (CMD_AGENTS, _("Manage configured subagents")),
        (CMD_QUEUE, _("Show or clear the prompt queue")),
        (CMD_YOLO, _("Toggle YOLO mode or set it explicitly (on/off)")),
        (CMD_STEALTH, _("Toggle stealth mode or set it explicitly (on/off)")),
        (CMD_NEW, _("Start a new chat session and clear the screen")),
        (CMD_CLEAR, _("Start a new chat session and clear the screen (alias for /new)")),
        (CMD_EXIT, _("Exit the REPL")),
        (CMD_QUIT, _("Exit the REPL (alias for /exit)")),
    )


@lru_cache(maxsize=4)
def _build_subcommands(_locale: str) -> Mapping[str, tuple[tuple[str, str], ...]]:
    queue_rm_desc = _("Remove a prompt from the queue")
    mcp_list_desc = _("List configured MCP servers and their status")
    return MappingProxyType(
        {
            CMD_MODEL: (
                ("list", _("List available Ollama models")),
                ("set", _("Switch to a different model")),
            ),
            CMD_EFFORT: (
                ("list", _("Show current reasoning effort")),
                ("set", _("Set reasoning effort level supported by the model, or 'default'")),
            ),
            CMD_CONTEXT: (
                ("list", _("Show current context window size")),
                ("set", _("Set context window size (e.g. 8192, 16384, max)")),
            ),
            CMD_PARAMS: (
                ("list", _("Show active model parameters and resolution sources")),
                ("set", _("Set a parameter value (e.g. /params set temperature 0.7)")),
            ),
            CMD_SESSION: (
                ("list", _("List all past sessions")),
                ("search", _("Search past sessions by keyword")),
                ("resume", _("Resume a previous session")),
                ("switch", _("Switch to a previous session (alias for resume)")),
                ("new", _("Start a new session")),
                ("export", _("Export session to Markdown")),
                ("delete", _("Delete a session from history")),
            ),
            CMD_TASK: (
                ("list", _("List all saved tasks")),
                ("create", _("Create a task with agent guidance")),
                ("run", _("Run a saved task prompt")),
                ("delete", _("Delete a saved task")),
            ),
            CMD_SKILL: (
                ("list", _("List all available skills")),
                ("show", _("Show skill details and instructions")),
                ("create", _("Create a skill with agent guidance")),
                ("delete", _("Delete a skill")),
            ),
            CMD_RAG: (
                ("status", _("Show current RAG database status")),
                ("list", _("List all RAG databases")),
                ("create", _("Create a new RAG database")),
                ("delete", _("Delete a RAG database")),
                ("load", _("Load a RAG database")),
                ("unload", _("Unload active RAG database")),
                ("add", _("Add file or directory to RAG")),
                ("files", _("List indexed files in active RAG database")),
                ("remove", _("Remove an indexed file from active RAG database")),
            ),
            CMD_MCP: (
                ("list", mcp_list_desc),
                ("status", mcp_list_desc),
                ("reload", _("Reload MCP servers and rebuild tool graph")),
            ),
            CMD_AGENTS: (("list", _("List configured subagents and their properties")),),
            CMD_QUEUE: (
                ("list", _("Show queued prompts")),
                ("clear", _("Clear all queued prompts")),
                ("rm", queue_rm_desc),
                ("remove", queue_rm_desc),
                ("delete", queue_rm_desc),
            ),
            CMD_YOLO: (
                ("on", _("Enable YOLO mode (bypasses confirmations)")),
                ("off", _("Disable YOLO mode")),
            ),
            CMD_STEALTH: (
                ("on", _("Enable stealth mode (no SQLite history)")),
                ("off", _("Disable stealth mode")),
            ),
        }
    )


def get_root_commands() -> tuple[tuple[str, str], ...]:
    """Return localized ``(command, description)`` pairs cached by active locale."""
    return _build_root_commands(get_locale())


def get_subcommands() -> Mapping[str, tuple[tuple[str, str], ...]]:
    """Return localized ``command -> ((subcommand, description), ...)`` cached by active locale."""
    return _build_subcommands(get_locale())
