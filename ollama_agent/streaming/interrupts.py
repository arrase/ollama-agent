"""Interrupt payload parsing and resume decision builders for LangGraph HITL."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_DECISION_TYPE_BY_KIND: dict[str, str] = {
    "approve": "approve",
    "allow": "approve",
    "reject": "reject",
    "edit": "edit",
    "respond": "respond",
}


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


def _parse_description(raw_description: object) -> tuple[str | None, str]:
    raw_desc = str(raw_description or "").strip()
    if raw_desc.startswith("[") and raw_desc.endswith("]"):
        inner = raw_desc[1:-1]
        if inner and not any(ch.isspace() or ch in "[]" for ch in inner):
            return inner, ""
    if raw_desc.startswith("Tool execution requires approval"):
        return None, ""
    return None, raw_desc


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
        agent_name, description = _parse_description(req.get("description"))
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
