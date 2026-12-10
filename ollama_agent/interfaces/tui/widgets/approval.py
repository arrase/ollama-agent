"""Docked interactive approval panel for Human-in-the-Loop (HITL) interrupts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from textual import events
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, ScrollableContainer, VerticalScroll
from textual.content import Content
from textual.message import Message
from textual.widgets import Button, Input, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from ....core import summarize_tool_args
from ....i18n import _
from ....streaming import (
    InterruptGroup,
    PendingAction,
    build_approval_options,
    build_decision,
    build_resume_payload,
    extract_execute_command,
    parse_custom_reply,
)
from ..theme import ACCENT_CORAL
from .approval_format import (
    format_action_details,
    format_approval_header,
    format_custom_header,
    format_custom_payload,
    format_question_header_and_details,
)
from .messages import AgentResponse, ApprovalOutcomeMessage, OutcomeVariant

ApprovalView = Literal[
    "menu",
    "reject_reason",
    "edit_command",
    "edit_command_multiline",
    "edit_json",
    "respond",
    "custom",
]

_HEADER_ID = "#approval-header"
_DETAILS_SCROLL_ID = "#approval-details-scroll"
_DETAILS_ID = "#approval-details"
_OPTIONS_ID = "#approval-options"
_INPUT_ID = "#approval-input"
_EDITOR_ID = "#approval-editor"
_ERROR_ID = "#approval-error"
_EDITOR_BAR_ID = "#approval-editor-bar"
_EDITOR_VIEWS: frozenset[ApprovalView] = frozenset({"edit_json", "edit_command_multiline"})
_SUBVIEW_VIEWS: frozenset[ApprovalView] = frozenset(
    {"reject_reason", "edit_command", "edit_command_multiline", "edit_json"}
)


@dataclass(frozen=True, slots=True)
class _ReviewStep:
    """Single user review prompt inside a batch of HITL interrupts."""

    group_index: int
    action: PendingAction | None = None
    custom_payload: object = None


@dataclass(slots=True)
class _ApprovalSession:
    """Active HITL review batch owned by :class:`ApprovalPanel`."""

    groups: list[InterruptGroup]
    steps: list[_ReviewStep]
    group_responses: list[Any]
    scroll: ScrollableContainer
    agent_msg: AgentResponse
    step_index: int = 0
    pending_allows: set[str] = field(default_factory=set)
    outcomes: list[ApprovalOutcomeMessage] = field(default_factory=list)

    @property
    def current_step(self) -> _ReviewStep:
        return self.steps[self.step_index]

    @property
    def current_action(self) -> PendingAction:
        action = self.current_step.action
        if action is None:
            raise RuntimeError("Expected an action step")
        return action

    @property
    def progress_suffix(self) -> str:
        return f" ({self.step_index + 1}/{len(self.steps)})" if len(self.steps) > 1 else ""


class ApprovalPanel(Container):
    """Docked bottom panel prompting the user to review HITL tool calls and questions."""

    class Submitted(Message):
        """Emitted when the user completes all review steps in an approval batch."""

        def __init__(
            self,
            *,
            resume_map: dict[str, Any],
            auto_approved_tools: frozenset[str],
            scroll: ScrollableContainer,
            agent_msg: AgentResponse,
        ) -> None:
            super().__init__()
            self.resume_map = resume_map
            self.auto_approved_tools = auto_approved_tools
            self.scroll = scroll
            self.agent_msg = agent_msg

    class Cancelled(Message):
        """Emitted when the user cancels an active approval batch."""

    class Dismissed(Message):
        """Emitted when the panel is silently dismissed without cancelling the batch."""

    class FooterChanged(Message):
        """Emitted when the approval panel updates the footer hints."""

        def __init__(self, *, mode: str, allowed: tuple[str, ...] | None = None) -> None:
            super().__init__()
            self.mode = mode
            self.allowed = allowed

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.display = False
        self._session: _ApprovalSession | None = None
        self._view: ApprovalView = "menu"
        self._respond_from_menu = False
        self._menu_option_ids: list[str] = []
        self._menu_shortcuts: dict[str, str] = {}
        self._footer_state: tuple[str, tuple[str, ...] | None] = ("menu", None)

    @property
    def is_active(self) -> bool:
        """Return True while an approval batch is being reviewed."""
        return self._session is not None

    @property
    def current_view(self) -> ApprovalView:
        """Return the currently rendered sub-view identifier."""
        return self._view

    @property
    def footer_state(self) -> tuple[str, tuple[str, ...] | None]:
        """Return ``(mode, allowed_decisions)`` for synchronizing :class:`AgentFooter`."""
        return self._footer_state

    @property
    def in_subview(self) -> bool:
        """Return True when the panel is in a back-navigable sub-view of the action menu."""
        return self._session is not None and (
            self._view in _SUBVIEW_VIEWS or (self._view == "respond" and self._respond_from_menu)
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
                Content.styled(_("Ctrl+S save · Esc back"), "dim"),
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
    ) -> bool:
        """Start reviewing one or more HITL interrupt groups sequentially.

        Returns ``True`` when at least one review step is displayed, or ``False``
        when *groups* contains no reviewable steps.
        """
        steps: list[_ReviewStep] = []
        responses: list[Any] = []
        for group_index, group in enumerate(groups):
            if group.is_custom:
                responses.append(None)
                steps.append(_ReviewStep(group_index=group_index, custom_payload=group.custom_payload))
            else:
                responses.append([])
                steps.extend(_ReviewStep(group_index=group_index, action=action) for action in group.actions)

        if not steps:
            self._reset()
            self.post_message(self.Dismissed())
            return False

        self._session = _ApprovalSession(
            groups=list(groups),
            steps=steps,
            group_responses=responses,
            scroll=scroll,
            agent_msg=agent_msg,
        )
        self._respond_from_menu = False
        self.display = True
        self._render_current_step()
        return True

    def dismiss(self) -> None:
        """Silently hide the panel and clear pending approval state without cancelling."""
        self._reset()
        self.post_message(self.Dismissed())

    def handle_escape(self) -> None:
        """Navigate back from an action sub-view, or cancel the active approval batch."""
        if self.in_subview:
            self._return_to_menu()
        else:
            self.cancel()

    def cancel(self) -> None:
        """Abort the active approval batch, record the outcome, and notify the app."""
        session = self._session
        if session is None:
            return
        agent_msg = session.agent_msg
        action = session.current_step.action
        outcomes = session.outcomes
        self._reset()

        for outcome in outcomes:
            if outcome.parent is not None:
                outcome.remove()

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

        self.post_message(self.Cancelled())

    def _reset(self) -> None:
        self._session = None
        self._view = "menu"
        self._respond_from_menu = False
        self._menu_option_ids = []
        self._menu_shortcuts = {}
        self.remove_class("question-mode")
        self._set_error("")
        self.display = False

    def _require_session(self) -> _ApprovalSession:
        if self._session is None:
            raise RuntimeError("No active approval session")
        return self._session

    def _set_footer(self, *, mode: str, allowed: tuple[str, ...] | None = None) -> None:
        self._footer_state = (mode, allowed)
        self.post_message(self.FooterChanged(mode=mode, allowed=allowed))

    def _set_error(self, message: str) -> None:
        err = self.query_one(_ERROR_ID, Static)
        err.update(Content.styled(f"✕ {message}", f"bold {ACCENT_CORAL}") if message else "")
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
        session = self._require_session()
        step = session.current_step
        self.query_one(_DETAILS_SCROLL_ID, VerticalScroll).scroll_home(animate=False)
        if step.action is None:
            self._show_custom_view(step.custom_payload, session.progress_suffix)
            return
        if set(step.action.allowed_decisions) == {"respond"}:
            self._show_respond_view(step.action, session.progress_suffix, from_menu=False)
            return
        self._show_menu_view(step.action, session.progress_suffix)

    def _show_menu_view(self, action: PendingAction, progress: str) -> None:
        self._view = "menu"
        self._respond_from_menu = False
        self.remove_class("question-mode")
        self.query_one(_HEADER_ID, Static).update(format_approval_header(action, progress))
        self.query_one(_DETAILS_ID, Static).update(format_action_details(action))

        options = build_approval_options(action)
        self._menu_option_ids = [opt.action_id for opt in options]
        self._menu_shortcuts = {opt.key: opt.action_id for opt in options}
        opts = self.query_one(_OPTIONS_ID, OptionList)
        opts.clear_options()
        for idx, opt in enumerate(options, 1):
            opts.add_option(Option(prompt=Content(f"{idx}. {opt.label}"), id=opt.action_id))
        opts.highlighted = 0

        self._set_subview_visibility(options=True)
        self._set_footer(mode="menu", allowed=action.allowed_decisions)
        opts.focus()

    def _open_input_view(
        self,
        view: ApprovalView,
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

    def _open_editor_view(self, view: ApprovalView, initial_text: str) -> None:
        self._view = view
        self._set_subview_visibility(editor=True)
        editor = self.query_one(_EDITOR_ID, TextArea)
        editor.text = initial_text
        self._set_footer(mode="editor")
        editor.focus()

    def _show_respond_view(self, action: PendingAction, progress: str, *, from_menu: bool = False) -> None:
        self._respond_from_menu = from_menu
        self.add_class("question-mode")
        header, details = format_question_header_and_details(action, progress)
        self.query_one(_HEADER_ID, Static).update(header)
        self.query_one(_DETAILS_ID, Static).update(details)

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

    def _show_custom_view(self, payload: object, progress: str) -> None:
        self._respond_from_menu = False
        self.add_class("question-mode")
        self.query_one(_HEADER_ID, Static).update(format_custom_header(progress))
        self.query_one(_DETAILS_ID, Static).update(format_custom_payload(payload))
        self._open_input_view(
            "custom",
            value="",
            placeholder=_("Enter JSON or text — Enter to send, Esc to cancel"),
            footer_mode="question",
        )

    def _open_edit_view(self, action: PendingAction) -> None:
        command, extra = extract_execute_command(action)
        if command is not None and not extra:
            if "\n" in command:
                self._open_editor_view("edit_command_multiline", command)
                return
            self._open_input_view(
                "edit_command",
                value=command,
                placeholder=_("Edit command — Enter to run, Esc to back"),
                footer_mode="input",
            )
            return

        self._open_editor_view("edit_json", json.dumps(action.args, indent=2, ensure_ascii=False, default=str))

    def _return_to_menu(self) -> None:
        session = self._require_session()
        self._show_menu_view(session.current_action, session.progress_suffix)

    def _record_action_decision(
        self,
        action: PendingAction,
        decision: dict[str, Any],
        outcome: str,
        *,
        variant: OutcomeVariant,
    ) -> None:
        session = self._require_session()
        session.group_responses[session.current_step.group_index].append(decision)
        eff_args = decision["edited_action"]["args"] if "edited_action" in decision else action.args
        session.outcomes.append(
            session.agent_msg.add_approval_outcome(
                variant=variant,
                tool_name=action.name,
                agent_name=action.agent_name,
                arg_summary=summarize_tool_args(action.name, eff_args),
                outcome_label=outcome,
            )
        )
        self._advance_or_finish()

    def _apply_immediate_decision(self, action: PendingAction, option_id: str) -> None:
        if option_id == "approve":
            self._record_action_decision(action, build_decision(action, "approve"), _("Approved"), variant="approved")
        elif option_id == "reject":
            self._record_action_decision(action, build_decision(action, "reject"), _("Rejected"), variant="rejected")
        elif option_id == "allow":
            self._require_session().pending_allows.add(action.name)
            self._record_action_decision(
                action, build_decision(action, "allow"), _("Allowed for session & approved"), variant="allowed"
            )

    def _select_menu_option(self, option_id: str) -> None:
        session = self._session
        if session is None:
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
        action = session.current_action
        if option_id == "edit":
            self._open_edit_view(action)
            return
        if option_id == "respond":
            self._show_respond_view(action, session.progress_suffix, from_menu=True)
            return
        self._apply_immediate_decision(action, option_id)

    def _submit_reject_reason(self, value: str) -> None:
        action = self._require_session().current_action
        reason = value.strip()
        decision = build_decision(action, "reject", reason=reason)
        outcome = f"{_('Rejected')}: {reason}" if reason else _("Rejected")
        self._record_action_decision(action, decision, outcome, variant="rejected")

    def _submit_command_edit(self, value: str) -> None:
        edited_cmd = value.strip()
        if not edited_cmd:
            self._set_error(_("Command cannot be empty."))
            return
        action = self._require_session().current_action
        edited_args = {**action.args, "command": edited_cmd}
        decision = build_decision(action, "edit", edited_args=edited_args)
        self._record_action_decision(action, decision, _("Edited"), variant="edited")

    def _submit_json_edit(self) -> None:
        action = self._require_session().current_action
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

    def _submit_editor(self) -> None:
        if self._view == "edit_command_multiline":
            self._submit_command_edit(self.query_one(_EDITOR_ID, TextArea).text)
        else:
            self._submit_json_edit()

    def _submit_respond(self, value: str) -> None:
        answer = value.strip()
        if not answer:
            self._set_error(_("Response cannot be empty."))
            return
        session = self._require_session()
        action = session.current_action
        session.group_responses[session.current_step.group_index].append(
            build_decision(action, "respond", response_text=answer)
        )
        question = str(action.args.get("question") or "").strip()
        if question:
            outcome = session.agent_msg.add_approval_outcome(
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
            outcome = session.agent_msg.add_approval_outcome(label, variant="answered", agent_name=action.agent_name)
        session.outcomes.append(outcome)
        self._advance_or_finish()

    def _submit_custom(self, value: str) -> None:
        session = self._require_session()
        parsed = parse_custom_reply(value)
        session.group_responses[session.current_step.group_index] = parsed
        session.outcomes.append(
            session.agent_msg.add_approval_outcome(f"{_('Response:')} {value.strip()}", variant="answered")
        )
        self._advance_or_finish()

    def _advance_or_finish(self) -> None:
        session = self._require_session()
        session.step_index += 1
        if session.step_index < len(session.steps):
            self._render_current_step()
            return
        self._finish()

    def _finish(self) -> None:
        session = self._require_session()
        resume_map = build_resume_payload(session.groups, session.group_responses)
        pending_allows = frozenset(session.pending_allows)
        scroll = session.scroll
        agent_msg = session.agent_msg
        self._reset()
        self.post_message(
            self.Submitted(
                resume_map=resume_map,
                auto_approved_tools=pending_allows,
                scroll=scroll,
                agent_msg=agent_msg,
            )
        )

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if (
            self._session is None
            or self._view != "menu"
            or event.option.id is None
            or event.option not in event.option_list.options
        ):
            return
        self._select_menu_option(event.option.id)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if self._session is None:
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
        if self._session is None or self._view not in _EDITOR_VIEWS:
            return
        if event.button.id == "approval-save-btn":
            self._submit_editor()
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

        option_id = self._menu_shortcuts.get(key)
        if option_id is None and key.isascii() and key.isdigit():
            idx = int(key) - 1
            if 0 <= idx < len(self._menu_option_ids):
                option_id = self._menu_option_ids[idx]

        if option_id is not None and option_id in self._menu_option_ids:
            event.stop()
            event.prevent_default()
            self._select_menu_option(option_id)

    def on_key(self, event: events.Key) -> None:
        if self._session is None:
            return
        key = event.key.lower()
        if key == "escape":
            event.stop()
            event.prevent_default()
            self.handle_escape()
            return
        if key == "ctrl+s" and self._view in _EDITOR_VIEWS:
            event.stop()
            event.prevent_default()
            self._submit_editor()
            return
        if self._view == "menu":
            self._handle_menu_key(event, key)
