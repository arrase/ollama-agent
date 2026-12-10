"""Interrupt payload parsing and resume decision builders for LangGraph HITL."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..i18n import _

_DECISION_TYPE_BY_KIND: dict[str, str] = {
    "approve": "approve",
    "allow": "approve",
    "reject": "reject",
    "edit": "edit",
    "respond": "respond",
}
_AGENT_BADGE_RE = re.compile(r"^\[agent:([^\]]+)\](?:\s+(.*))?$", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ApprovalOption:
    """Single interactive HITL menu choice shared by CLI and TUI renderers."""

    key: str
    action_id: str
    label: str
    short_label: str


@dataclass(frozen=True, slots=True)
class PendingAction:
    """Single tool call awaiting human review inside an HITL interrupt."""

    name: str
    args: dict[str, Any]
    allowed_decisions: tuple[str, ...]
    description: str = ""
    agent_name: str | None = None


@dataclass(frozen=True, slots=True)
class InterruptGroup:
    """One LangGraph Interrupt unpacked for review, preserving its interrupt ID."""

    interrupt_id: str
    actions: tuple[PendingAction, ...] = ()
    custom_payload: Any = None
    is_custom: bool = False


def build_approval_options(action: PendingAction) -> list[ApprovalOption]:
    """Build canonical HITL approval options in fixed shortcut order (y, e, n, r, d, a, c)."""
    allowed = set(action.allowed_decisions)
    options: list[ApprovalOption] = []
    if "approve" in allowed:
        options.append(ApprovalOption("y", "approve", _("Approve (y)"), _("approve")))
    if "edit" in allowed:
        options.append(ApprovalOption("e", "edit", _("Edit arguments (e)"), _("edit")))
    if "reject" in allowed:
        options.append(ApprovalOption("n", "reject", _("Reject (n)"), _("reject")))
        options.append(ApprovalOption("r", "reject_reason", _("Reject with reason (r)"), _("reason")))
    if "respond" in allowed:
        options.append(ApprovalOption("d", "respond", _("Respond directly (d)"), _("respond")))
    if "approve" in allowed:
        allow_label = _("Allow '{name}' for session (a)", name=action.name) if action.name else _("Allow Session (a)")
        options.append(ApprovalOption("a", "allow", allow_label, _("allow")))
    options.append(ApprovalOption("c", "cancel", _("Cancel (c)"), _("cancel")))
    return options


def extract_execute_command(action: PendingAction) -> tuple[str | None, dict[str, Any]]:
    """Split an ``execute`` tool's command from any remaining arguments."""
    if action.name == "execute" and "command" in action.args:
        extra = {k: v for k, v in action.args.items() if k != "command"}
        return str(action.args["command"]), extra
    return None, dict(action.args)


def parse_custom_reply(raw: str) -> Any:  # noqa: ANN401
    """Parse a custom interrupt reply, decoding JSON only for explicit objects or arrays."""
    stripped = raw.strip()
    if stripped.startswith(("{", "[")):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return stripped


def _parse_description(
    raw_description: object,
    explicit_agent: object = None,
) -> tuple[str | None, str]:
    agent_name = str(explicit_agent).strip() if explicit_agent is not None else ""
    raw_desc = str(raw_description or "").strip()
    if (match := _AGENT_BADGE_RE.match(raw_desc)) and (badge_agent := match.group(1).strip()):
        if not agent_name:
            agent_name = badge_agent
        raw_desc = (match.group(2) or "").strip()
    if raw_desc.startswith("Tool execution requires approval"):
        raw_desc = ""
    return (agent_name or None), raw_desc


def _parse_action_requests(value: Mapping[str, Any]) -> tuple[PendingAction, ...]:
    action_requests = list(value["action_requests"])
    review_configs = list(value.get("review_configs") or ())
    normalized_configs = [
        (str(cfg["action_name"]), tuple(dict.fromkeys(str(d) for d in cfg["allowed_decisions"])))
        for cfg in review_configs
    ]
    config_map = dict(normalized_configs)
    positional = len(normalized_configs) == len(action_requests)

    actions: list[PendingAction] = []
    for i, req in enumerate(action_requests):
        name = str(req["name"])
        if positional and normalized_configs[i][0] == name:
            allowed = normalized_configs[i][1]
        else:
            allowed = config_map.get(name, ("approve", "reject"))
        agent_name, description = _parse_description(req.get("description"), req.get("agent_name"))
        actions.append(
            PendingAction(
                name=name,
                args=dict(req.get("args") or {}),
                allowed_decisions=allowed,
                description=description,
                agent_name=agent_name,
            )
        )
    return tuple(actions)


def parse_interrupts(interrupt_event: Mapping[str, Any]) -> list[InterruptGroup]:
    """Unpack a streaming interrupt event into typed groups keyed by interrupt ID."""
    groups: list[InterruptGroup] = []
    for intr in interrupt_event["interrupts"]:
        raw_id = getattr(intr, "id", "")
        intr_id = "" if raw_id is None else str(raw_id)
        value = intr.value
        if isinstance(value, Mapping) and "action_requests" in value:
            groups.append(InterruptGroup(interrupt_id=intr_id, actions=_parse_action_requests(value)))
        else:
            groups.append(InterruptGroup(interrupt_id=intr_id, custom_payload=value, is_custom=True))
    return groups


def build_decision(
    action: PendingAction,
    kind: str,
    *,
    reason: str = "",
    edited_args: dict[str, Any] | None = None,
    response_text: str = "",
) -> dict[str, Any]:
    """Build a single LangGraph HITL decision payload for *action*."""
    decision_type = _DECISION_TYPE_BY_KIND.get(kind)
    if decision_type is None:
        raise ValueError(f"Unknown action: {kind}")
    if decision_type not in action.allowed_decisions:
        raise ValueError(f"Decision '{decision_type}' is not allowed for '{action.name}'")
    if decision_type == "approve":
        return {"type": "approve"}
    if decision_type == "reject":
        cleaned = reason.strip()
        return {"type": "reject", "message": cleaned} if cleaned else {"type": "reject"}
    if decision_type == "edit":
        if not isinstance(edited_args, dict):
            raise ValueError("edited_args must be a dict for edit decision")
        return {"type": "edit", "edited_action": {"name": action.name, "args": edited_args}}
    cleaned_response = response_text.strip()
    if not cleaned_response:
        raise ValueError("response_text cannot be empty for respond decision")
    return {"type": "respond", "message": cleaned_response}


def build_resume_payload(
    groups: Sequence[InterruptGroup],
    responses: Sequence[list[dict[str, Any]] | Any],
) -> dict[str, Any]:
    """Build the ``Command(resume=...)`` mapping keyed by interrupt ID."""
    return {
        group.interrupt_id: (resp if group.is_custom else {"decisions": resp})
        for group, resp in zip(groups, responses, strict=True)
    }
