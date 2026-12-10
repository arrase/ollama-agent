"""Pure Textual Content formatting helpers for the HITL approval panel."""

from __future__ import annotations

import json
from typing import Any

from textual.content import Content

from ....i18n import _
from ....streaming import PendingAction, extract_execute_command
from ..theme import ACCENT_AMBER, ACCENT_EMERALD, ACCENT_SKY, ACCENT_STEALTH, FG_SECONDARY


def format_arg_lines(args: dict[str, Any]) -> list[Content]:
    """Render tool arguments as styled ``key: value`` lines."""
    lines: list[Content] = []
    for key, val in args.items():
        val_str = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)
        lines.append(Content.assemble((f"{key}:", f"bold {FG_SECONDARY}"), f" {val_str}"))
    return lines


def format_action_details(action: PendingAction) -> Content:
    """Format a pending tool call's description and arguments for the approval panel."""
    lines: list[Content] = []
    if action.description:
        lines.append(Content.styled(action.description, "dim"))
    command, extra = extract_execute_command(action)
    if command is not None:
        lines.append(Content.assemble(("$", f"bold {ACCENT_EMERALD}"), f" {command}"))
        lines.extend(format_arg_lines(extra))
    elif extra:
        lines.extend(format_arg_lines(extra))
    else:
        lines.append(Content.styled("{}", "dim"))
    return Content("\n").join(lines)


def format_custom_payload(payload: object) -> Content:
    """Format an arbitrary custom interrupt payload as plain text or JSON."""
    if isinstance(payload, str):
        return Content(payload)
    return Content(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def format_approval_header(action: PendingAction, progress: str) -> Content:
    """Format the approval panel header line for a tool review menu."""
    parts = [Content.styled(f"⚠ {_('Action Approval')}{progress}", f"bold {ACCENT_AMBER}")]
    if action.agent_name:
        parts.append(Content.styled(f"[{action.agent_name}]", f"bold {ACCENT_STEALTH}"))
    parts.append(Content.styled(action.name, f"bold {ACCENT_SKY}"))
    return Content.assemble(" ", ("·", "dim"), " ").join(parts)


def format_question_header_and_details(action: PendingAction, progress: str) -> tuple[Content, Content]:
    """Format header and body content for a direct-response or ``ask_user`` interrupt."""
    parts = [Content.styled(f"💬 {_('Agent Question')}{progress}", f"bold {ACCENT_SKY}")]
    if action.agent_name:
        parts.append(Content.styled(f"[{action.agent_name}]", f"bold {ACCENT_STEALTH}"))
    question = str(action.args.get("question") or "").strip()
    if not question:
        parts.append(Content.styled(action.name, f"bold {ACCENT_SKY}"))
    header = Content.assemble(" ", ("·", "dim"), " ").join(parts)

    if question:
        detail_lines: list[Content] = []
        if action.description:
            detail_lines.append(Content.styled(action.description, "dim"))
        detail_lines.append(Content(question))
        return header, Content("\n").join(detail_lines)
    return header, format_action_details(action)


def format_custom_header(progress: str) -> Content:
    """Format the approval panel header line for a custom interrupt payload."""
    return Content.styled(f"💬 {_('Input Required')}{progress}", f"bold {ACCENT_SKY}")
