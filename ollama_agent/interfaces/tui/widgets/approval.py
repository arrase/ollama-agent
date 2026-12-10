"""Docked interactive approval panel for Human-in-the-Loop (HITL) interrupts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from rich.markup import escape
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, ScrollableContainer, VerticalScroll
from textual.widgets import Button, Input, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from ....core import summarize_tool_args
from ....i18n import _
from ....streaming import InterruptGroup, PendingAction, build_decision, build_resume_payload
from ..theme import (
    ACCENT_AMBER,
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_SKY,
    ACCENT_STEALTH,
    FG_SECONDARY,
)
from .footer import AgentFooter
from .input import ReplInput
from .messages import AgentResponse, OutcomeVariant

_ApprovalView = Literal["menu", "reject_reason", "edit_command", "edit_json", "respond", "custom"]

_HEADER_ID = "#approval-header"
_DETAILS_SCROLL_ID = "#approval-details-scroll"
_DETAILS_ID = "#approval-details"
_OPTIONS_ID = "#approval-options"
_INPUT_ID = "#approval-input"
_EDITOR_ID = "#approval-editor"
_ERROR_ID = "#approval-error"
_EDITOR_BAR_ID = "#approval-editor-bar"


@dataclass(frozen=True, slots=True)
class _ReviewStep:
    """Single user review prompt inside a batch of HITL interrupts."""

    group_index: int
    action: PendingAction | None = None
    custom_payload: Any = None


def _format_arg_lines(args: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key, val in args.items():
        val_str = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        lines.append(f"[bold {FG_SECONDARY}]{escape(str(key))}:[/bold {FG_SECONDARY}] {escape(val_str)}")
    return lines


def _format_action_details(action: PendingAction) -> str:
    lines: list[str] = []
    if action.description:
        lines.append(f"[dim]{escape(action.description)}[/dim]")
    if action.name == "execute" and "command" in action.args:
        lines.append(f"[bold {ACCENT_EMERALD}]$[/bold {ACCENT_EMERALD}] {escape(str(action.args['command']))}")
        extra = {k: v for k, v in action.args.items() if k != "command"}
        lines.extend(_format_arg_lines(extra))
    elif action.args:
        lines.extend(_format_arg_lines(action.args))
    else:
        lines.append("[dim]{}[/dim]")
    return "\n".join(lines)


def _format_custom_payload(payload: Any) -> str:
    if isinstance(payload, str):
        return escape(payload)
    return escape(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _build_menu_entries(action: PendingAction) -> list[tuple[str, str]]:
    allowed = set(action.allowed_decisions)
    entries: list[tuple[str, str]] = []
    if "approve" in allowed:
        entries.append(("approve", _("Approve (y)")))
    if "edit" in allowed:
        entries.append(("edit", _("Edit arguments (e)")))
    if "reject" in allowed:
        entries.append(("reject", _("Reject (n)")))
        entries.append(("reject_reason", _("Reject with reason (r)")))
    if "respond" in allowed:
        entries.append(("respond", _("Respond directly (d)")))
    if "approve" in allowed:
        entries.append(("allow", _("Allow '{name}' for session (a)", name=action.name)))
    entries.append(("cancel", _("Cancel (c)")))
    return entries


class ApprovalPanel(Container):
    """Docked bottom panel prompting the user to review HITL tool calls and questions."""

    _MENU_SHORTCUTS: ClassVar[dict[str, str]] = {
        "y": "approve",
        "e": "edit",
        "n": "reject",
        "r": "reject_reason",
        "d": "respond",
        "a": "allow",
        "c": "cancel",
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.display = False
        self._active = False
        self._view: _ApprovalView = "menu"
        self._respond_from_menu = False
        self._groups: list[InterruptGroup] = []
        self._steps: list[_ReviewStep] = []
        self._step_index = 0
        self._group_responses: list[Any] = []
        self._menu_option_ids: list[str] = []
        self._pending_allows: set[str] = set()
        self._scroll: ScrollableContainer | None = None
        self._agent_msg: AgentResponse | None = None

    @property
    def _tui_app(self) -> Any:
        return self.app

    @property
    def in_subview(self) -> bool:
        """Return True when the panel is in a back-navigable sub-view of the action menu."""
        return self._active and (
            self._view in ("reject_reason", "edit_command", "edit_json")
            or (self._view == "respond" and self._respond_from_menu)
        )

    def compose(self) -> ComposeResult:
        yield Static("", id=_HEADER_ID.lstrip("#"), classes="approval-title")
        with VerticalScroll(id=_DETAILS_SCROLL_ID.lstrip("#"), classes="approval-details"):
            yield Static("", id=_DETAILS_ID.lstrip("#"))
        yield OptionList(id=_OPTIONS_ID.lstrip("#"))
        yield Input(id=_INPUT_ID.lstrip("#"), classes="approval-input", select_on_focus=False)
        yield TextArea(
            "",
            id=_EDITOR_ID.lstrip("#"),
            classes="approval-editor",
            show_line_numbers=False,
            highlight_cursor_line=False,
        )
        yield Static("", id=_ERROR_ID.lstrip("#"), classes="approval-error")
        with Horizontal(id=_EDITOR_BAR_ID.lstrip("#"), classes="approval-editor-bar"):
            yield Button(_("Save & Run"), id="approval-save-btn", variant="success", classes="approval-editor-btn")
            yield Button(_("Back"), id="approval-back-btn", classes="approval-editor-btn")
            yield Static(
                f"[dim]{_('Ctrl+S save · Esc back')}[/dim]",
                id="approval-editor-hint",
                classes="approval-hint",
            )

    def on_mount(self) -> None:
        self.query_one(_DETAILS_SCROLL_ID, VerticalScroll).can_focus = False

    def start(
        self,
        groups: list[InterruptGroup],
        *,
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
    ) -> None:
        """Start reviewing one or more HITL interrupt groups sequentially."""
        steps: list[_ReviewStep] = []
        responses: list[Any] = []
        for group_index, group in enumerate(groups):
            if group.is_custom:
                responses.append(None)
                steps.append(_ReviewStep(group_index=group_index, custom_payload=group.custom_payload))
            else:
                responses.append([])
                steps.extend(_ReviewStep(group_index=group_index, action=action) for action in group.actions)

        app = self._tui_app
        if not steps:
            self._reset()
            app._clear_approval_state()
            app.query_one(ReplInput).focus()
            return

        self._groups = list(groups)
        self._steps = steps
        self._step_index = 0
        self._group_responses = responses
        self._pending_allows.clear()
        self._respond_from_menu = False
        self._scroll = scroll
        self._agent_msg = agent_msg
        self._active = True
        app._is_approval_pending = True
        self.display = True
        self._render_current_step()

    def dismiss(self) -> None:
        """Silently hide the panel and clear pending approval state without cancelling."""
        self._reset()
        self._tui_app._clear_approval_state()

    def handle_escape(self) -> None:
        """Navigate back from an action sub-view, or cancel the active approval batch."""
        if self.in_subview:
            self._return_to_menu()
        else:
            self.cancel()

    def cancel(self) -> None:
        """Abort the active approval batch, hide the panel, and notify the app."""
        if not self._active:
            return
        agent_msg = self._agent_msg
        action = self._current_step().action
        self._reset()
        app = self._tui_app
        app._clear_approval_state()

        if agent_msg is not None:
            agent_msg.finish_generation()
            if action is not None:
                agent_msg.add_approval_outcome(
                    variant="cancelled",
                    tool_name=action.name,
                    agent_name=action.agent_name,
                    arg_summary=summarize_tool_args(action.name, action.args),
                    outcome_label=_("Cancelled"),
                )
            else:
                agent_msg.add_approval_outcome(_("Cancelled"), variant="cancelled")

        if app._prompt_queue:
            app._prompt_queue.clear()
            app._update_queue_ui()
        app._current_worker = app.run_worker(app.cancel_approval())

    def _reset(self) -> None:
        self._active = False
        self._view = "menu"
        self._respond_from_menu = False
        self._groups = []
        self._steps = []
        self._step_index = 0
        self._group_responses = []
        self._menu_option_ids = []
        self._pending_allows.clear()
        self._scroll = None
        self._agent_msg = None
        self.remove_class("question-mode")
        self._set_error("")
        self.display = False

    def _current_step(self) -> _ReviewStep:
        return self._steps[self._step_index]

    def _current_action(self) -> PendingAction:
        action = self._current_step().action
        if action is None:
            raise RuntimeError("Expected an action step")
        return action

    def _progress_suffix(self) -> str:
        return f" ({self._step_index + 1}/{len(self._steps)})" if len(self._steps) > 1 else ""

    def _set_footer(self, *, mode: str, allowed: tuple[str, ...] | None = None) -> None:
        self._tui_app.query_one(AgentFooter).set_approval(True, mode=mode, allowed=allowed)

    def _set_error(self, message: str) -> None:
        err = self.query_one(_ERROR_ID, Static)
        err.update(f"[bold {ACCENT_CORAL}]✕ {escape(message)}[/bold {ACCENT_CORAL}]" if message else "")
        err.display = bool(message)

    def _set_subview_visibility(
        self,
        *,
        options: bool = False,
        line_input: bool = False,
        editor: bool = False,
    ) -> None:
        self.query_one(_DETAILS_SCROLL_ID, VerticalScroll).display = not editor
        self.query_one(_OPTIONS_ID, OptionList).display = options
        self.query_one(_INPUT_ID, Input).display = line_input
        self.query_one(_EDITOR_ID, TextArea).display = editor
        self.query_one(_EDITOR_BAR_ID, Horizontal).display = editor
        self._set_error("")

    def _render_current_step(self) -> None:
        step = self._current_step()
        self.query_one(_DETAILS_SCROLL_ID, VerticalScroll).scroll_home(animate=False)
        if step.action is None:
            self._show_custom_view(step.custom_payload)
            return
        if set(step.action.allowed_decisions) == {"respond"}:
            self._show_respond_view(step.action, from_menu=False)
            return
        self._show_menu_view(step.action)

    def _show_menu_view(self, action: PendingAction) -> None:
        self._view = "menu"
        self._respond_from_menu = False
        self.remove_class("question-mode")
        parts = [f"[bold {ACCENT_AMBER}]⚠ {_('Action Approval')}{self._progress_suffix()}[/bold {ACCENT_AMBER}]"]
        if action.agent_name:
            parts.append(f"[bold {ACCENT_STEALTH}]{escape(f'[{action.agent_name}]')}[/bold {ACCENT_STEALTH}]")
        parts.append(f"[bold {ACCENT_SKY}]{escape(action.name)}[/bold {ACCENT_SKY}]")
        self.query_one(_HEADER_ID, Static).update(" [dim]·[/dim] ".join(parts))
        self.query_one(_DETAILS_ID, Static).update(_format_action_details(action))

        entries = _build_menu_entries(action)
        self._menu_option_ids = [opt_id for opt_id, _label in entries]
        opts = self.query_one(_OPTIONS_ID, OptionList)
        opts.clear_options()
        for idx, (opt_id, label) in enumerate(entries, 1):
            opts.add_option(Option(prompt=Text(f"{idx}. {label}"), id=opt_id))
        opts.highlighted = 0

        self._set_subview_visibility(options=True)
        self._set_footer(mode="menu", allowed=action.allowed_decisions)
        opts.focus()

    def _open_input_view(
        self,
        view: _ApprovalView,
        *,
        value: str,
        placeholder: str,
        footer_mode: str,
    ) -> None:
        self._view = view
        self._set_subview_visibility(line_input=True)
        inp = self.query_one(_INPUT_ID, Input)
        inp.value = value
        inp.placeholder = placeholder
        inp.cursor_position = len(value)
        self._set_footer(mode=footer_mode)
        inp.focus()

    def _show_respond_view(self, action: PendingAction, *, from_menu: bool = False) -> None:
        self._respond_from_menu = from_menu
        self.add_class("question-mode")
        parts = [f"[bold {ACCENT_SKY}]💬 {_('Agent Question')}{self._progress_suffix()}[/bold {ACCENT_SKY}]"]
        if action.agent_name:
            parts.append(f"[bold {ACCENT_STEALTH}]{escape(f'[{action.agent_name}]')}[/bold {ACCENT_STEALTH}]")
        question = str(action.args.get("question") or "").strip()
        if not question:
            parts.append(f"[bold {ACCENT_SKY}]{escape(action.name)}[/bold {ACCENT_SKY}]")
        self.query_one(_HEADER_ID, Static).update(" [dim]·[/dim] ".join(parts))

        if question:
            detail_lines: list[str] = []
            if action.description:
                detail_lines.append(f"[dim]{escape(action.description)}[/dim]")
            detail_lines.append(escape(question))
            details_markup = "\n".join(detail_lines)
        else:
            details_markup = _format_action_details(action)
        self.query_one(_DETAILS_ID, Static).update(details_markup)

        placeholder = (
            _("Type your response — Enter to send, Esc to back")
            if from_menu
            else _("Type your answer — Enter to send, Esc to cancel")
        )
        self._open_input_view(
            "respond",
            value="",
            placeholder=placeholder,
            footer_mode="input" if from_menu else "question",
        )

    def _show_custom_view(self, payload: Any) -> None:
        self._respond_from_menu = False
        self.add_class("question-mode")
        header = f"[bold {ACCENT_SKY}]💬 {_('Input Required')}{self._progress_suffix()}[/bold {ACCENT_SKY}]"
        self.query_one(_HEADER_ID, Static).update(header)
        self.query_one(_DETAILS_ID, Static).update(_format_custom_payload(payload))
        self._open_input_view(
            "custom",
            value="",
            placeholder=_("Enter JSON or text — Enter to send, Esc to cancel"),
            footer_mode="question",
        )

    def _open_edit_view(self, action: PendingAction) -> None:
        if action.name == "execute":
            self._open_input_view(
                "edit_command",
                value=str(action.args.get("command") or ""),
                placeholder=_("Edit command — Enter to run, Esc to back"),
                footer_mode="input",
            )
            return

        self._view = "edit_json"
        self._set_subview_visibility(editor=True)
        editor = self.query_one(_EDITOR_ID, TextArea)
        editor.text = json.dumps(action.args, indent=2, ensure_ascii=False)
        self._set_footer(mode="editor")
        editor.focus()

    def _return_to_menu(self) -> None:
        self._show_menu_view(self._current_action())

    def _record_action_decision(
        self,
        action: PendingAction,
        decision: dict[str, Any],
        outcome: str,
        *,
        variant: OutcomeVariant,
    ) -> None:
        step = self._current_step()
        self._group_responses[step.group_index].append(decision)
        if self._agent_msg is not None:
            edited = decision.get("edited_action")
            eff_name = action.name
            eff_args = action.args
            if isinstance(edited, dict):
                if "name" in edited:
                    eff_name = str(edited["name"])
                if isinstance(edited.get("args"), dict):
                    eff_args = edited["args"]
            self._agent_msg.add_approval_outcome(
                variant=variant,
                tool_name=eff_name,
                agent_name=action.agent_name,
                arg_summary=summarize_tool_args(eff_name, eff_args),
                outcome_label=outcome,
            )
        self._advance_or_finish()

    def _apply_immediate_decision(self, action: PendingAction, option_id: str) -> None:
        if option_id == "approve":
            self._record_action_decision(action, build_decision(action, "approve"), _("Approved"), variant="approved")
        elif option_id == "reject":
            self._record_action_decision(action, build_decision(action, "reject"), _("Rejected"), variant="rejected")
        elif option_id == "allow":
            self._pending_allows.add(action.name)
            self._record_action_decision(
                action, build_decision(action, "allow"), _("Allowed for session & approved"), variant="allowed"
            )

    def _select_menu_option(self, option_id: str) -> None:
        if not self._active:
            return
        if option_id == "cancel":
            self.cancel()
            return
        if option_id == "reject_reason":
            self._open_input_view(
                "reject_reason",
                value="",
                placeholder=_("Reason for rejection — Enter to submit, Esc to back"),
                footer_mode="input",
            )
            return
        action = self._current_action()
        if option_id == "edit":
            self._open_edit_view(action)
            return
        if option_id == "respond":
            self._show_respond_view(action, from_menu=True)
            return
        self._apply_immediate_decision(action, option_id)

    def _submit_reject_reason(self, value: str) -> None:
        action = self._current_action()
        reason = value.strip()
        decision = build_decision(action, "reject", reason=reason)
        outcome = f"{_('Rejected')}: {reason}" if reason else _("Rejected")
        self._record_action_decision(action, decision, outcome, variant="rejected")

    def _submit_command_edit(self, value: str) -> None:
        edited_cmd = value.strip()
        if not edited_cmd:
            self._set_error(_("Command cannot be empty."))
            return
        action = self._current_action()
        edited_args = {**action.args, "command": edited_cmd}
        decision = build_decision(action, "edit", edited_args=edited_args)
        self._record_action_decision(action, decision, _("Edited"), variant="edited")

    def _submit_json_edit(self) -> None:
        action = self._current_action()
        raw = self.query_one(_EDITOR_ID, TextArea).text
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._set_error(_("Invalid JSON: {exc}", exc=exc.msg))
            return
        if not isinstance(parsed, dict):
            self._set_error(_("Arguments must be a JSON object."))
            return
        decision = build_decision(action, "edit", edited_args=parsed)
        self._record_action_decision(action, decision, _("Edited"), variant="edited")

    def _submit_respond(self, value: str) -> None:
        answer = value.strip()
        if not answer:
            self._set_error(_("Response cannot be empty."))
            return
        step = self._current_step()
        action = self._current_action()
        self._group_responses[step.group_index].append(build_decision(action, "respond", response_text=answer))
        if self._agent_msg is not None:
            question = str(action.args.get("question") or "").strip()
            if question:
                self._agent_msg.add_approval_outcome(
                    answer,
                    variant="answered",
                    agent_name=action.agent_name,
                    question=question,
                )
            else:
                label = (
                    f"{_('Answer:')} {answer}"
                    if "question" in action.args
                    else f"{action.name} — {_('Response:')} {answer}"
                )
                self._agent_msg.add_approval_outcome(label, variant="answered", agent_name=action.agent_name)
        self._advance_or_finish()

    def _submit_custom(self, value: str) -> None:
        raw = value.strip()
        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
        step = self._current_step()
        self._group_responses[step.group_index] = parsed
        if self._agent_msg is not None:
            self._agent_msg.add_approval_outcome(f"{_('Response:')} {raw}", variant="answered")
        self._advance_or_finish()

    def _advance_or_finish(self) -> None:
        self._step_index += 1
        if self._step_index < len(self._steps):
            self._render_current_step()
            return
        self._finish()

    def _finish(self) -> None:
        resume_map = build_resume_payload(self._groups, self._group_responses)
        pending_allows = set(self._pending_allows)
        scroll = self._scroll
        agent_msg = self._agent_msg
        self._reset()
        app = self._tui_app
        app._clear_approval_state()

        if scroll is None or agent_msg is None:
            return

        if pending_allows:
            app.repl.runtime.auto_approved_tools.update(pending_allows)
        app._is_generating = True
        app.query_one(AgentFooter).set_generating(True)
        app._current_worker = app.run_worker(app._handle_approval_decision(resume_map, scroll, agent_msg))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if self._view == "menu" and event.option.id is not None:
            self._select_menu_option(event.option.id)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if not self._active:
            return
        if self._view == "reject_reason":
            self._submit_reject_reason(event.value)
        elif self._view == "edit_command":
            self._submit_command_edit(event.value)
        elif self._view == "respond":
            self._submit_respond(event.value)
        elif self._view == "custom":
            self._submit_custom(event.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if not self._active:
            return
        if event.button.id == "approval-save-btn":
            self._submit_json_edit()
        elif event.button.id == "approval-back-btn":
            self._return_to_menu()

    def _handle_menu_key(self, event: events.Key, key: str) -> None:
        if key in ("j", "k"):
            event.stop()
            event.prevent_default()
            opts = self.query_one(_OPTIONS_ID, OptionList)
            if key == "j":
                opts.action_cursor_down()
            else:
                opts.action_cursor_up()
            return

        option_id = self._MENU_SHORTCUTS.get(key)
        if option_id is None and key.isdigit():
            idx = int(key) - 1
            if 0 <= idx < len(self._menu_option_ids):
                option_id = self._menu_option_ids[idx]

        if option_id is not None and option_id in self._menu_option_ids:
            event.stop()
            event.prevent_default()
            self._select_menu_option(option_id)

    def on_key(self, event: events.Key) -> None:
        if not self._active:
            return
        key = event.key.lower()
        if key == "escape":
            event.stop()
            event.prevent_default()
            self.handle_escape()
            return
        if key == "ctrl+s" and self._view == "edit_json":
            event.stop()
            event.prevent_default()
            self._submit_json_edit()
            return
        if self._view == "menu":
            self._handle_menu_key(event, key)
