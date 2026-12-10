"""Pure Rich-markup formatting helpers for the HITL approval panel."""

from __future__ import annotations

import json
from typing import Any

from rich.markup import escape

from ....i18n import _
from ....streaming import PendingAction, extract_execute_command
from ..theme import ACCENT_AMBER, ACCENT_EMERALD, ACCENT_SKY, ACCENT_STEALTH, FG_SECONDARY


def format_arg_lines(args: dict[str, Any]) -> list[str]:
    """Render tool arguments as Rich-escaped ``key: value`` lines."""
    lines: list[str] = []
    for key, val in args.items():
        val_str = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        lines.append(f"[bold {FG_SECONDARY}]{escape(str(key))}:[/bold {FG_SECONDARY}] {escape(val_str)}")
    return lines


def format_action_details(action: PendingAction) -> str:
    """Format a pending tool call's description and arguments for the approval panel."""
    lines: list[str] = []
    if action.description:
        lines.append(f"[dim]{escape(action.description)}[/dim]")
    command, extra = extract_execute_command(action)
    if command is not None:
        lines.append(f"[bold {ACCENT_EMERALD}]$[/bold {ACCENT_EMERALD}] {escape(command)}")
        lines.extend(format_arg_lines(extra))
    elif extra:
        lines.extend(format_arg_lines(extra))
    else:
        lines.append("[dim]{}[/dim]")
    return "\n".join(lines)


def format_custom_payload(payload: object) -> str:
    """Format an arbitrary custom interrupt payload as Rich-escaped text or JSON."""
    if isinstance(payload, str):
        return escape(payload)
    return escape(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def format_approval_header(action: PendingAction, progress: str) -> str:
    """Format the approval panel header line for a tool review menu."""
    title = escape(f"{_('Action Approval')}{progress}")
    parts = [f"[bold {ACCENT_AMBER}]⚠ {title}[/bold {ACCENT_AMBER}]"]
    if action.agent_name:
        parts.append(f"[bold {ACCENT_STEALTH}]{escape(f'[{action.agent_name}]')}[/bold {ACCENT_STEALTH}]")
    parts.append(f"[bold {ACCENT_SKY}]{escape(action.name)}[/bold {ACCENT_SKY}]")
    return " [dim]·[/dim] ".join(parts)


def format_question_header_and_details(action: PendingAction, progress: str) -> tuple[str, str]:
    """Format header and body markup for a direct-response or ``ask_user`` interrupt."""
    title = escape(f"{_('Agent Question')}{progress}")
    parts = [f"[bold {ACCENT_SKY}]💬 {title}[/bold {ACCENT_SKY}]"]
    if action.agent_name:
        parts.append(f"[bold {ACCENT_STEALTH}]{escape(f'[{action.agent_name}]')}[/bold {ACCENT_STEALTH}]")
    question = str(action.args.get("question") or "").strip()
    if not question:
        parts.append(f"[bold {ACCENT_SKY}]{escape(action.name)}[/bold {ACCENT_SKY}]")
    header = " [dim]·[/dim] ".join(parts)

    if question:
        detail_lines: list[str] = []
        if action.description:
            detail_lines.append(f"[dim]{escape(action.description)}[/dim]")
        detail_lines.append(escape(question))
        return header, "\n".join(detail_lines)
    return header, format_action_details(action)


def format_custom_header(progress: str) -> str:
    """Format the approval panel header line for a custom interrupt payload."""
    title = escape(f"{_('Input Required')}{progress}")
    return f"[bold {ACCENT_SKY}]💬 {title}[/bold {ACCENT_SKY}]"
