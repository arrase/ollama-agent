"""Interactive multiline input widget with prompt history and autocomplete handling."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, ClassVar, cast

from rich.markup import escape
from textual import events
from textual.binding import BindingType
from textual.message import Message
from textual.widgets import OptionList, TextArea

from ....agent.episodic_memory import HistoryError, load_past_user_prompts
from ....i18n import _
from ..completion import is_exact_completion_match

if TYPE_CHECKING:
    from ..app import OllamaAgentApp

_log = logging.getLogger(__name__)
_MAX_INPUT_HEIGHT = 8


class ReplInput(TextArea):
    """Interactive input field that captures Tab/arrow keys for autocomplete."""

    BINDINGS: ClassVar[list[BindingType]] = [
        ("ctrl+v", "paste", _("Paste")),
        ("super+v", "paste", _("Paste")),
        ("shift+insert", "paste", _("Paste")),
    ]

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("highlight_cursor_line", False)
        kwargs.setdefault("show_line_numbers", False)
        kwargs.setdefault("placeholder", _("Ask anything, / for commands, @ for files..."))
        super().__init__(**kwargs)
        self._history: list[str] = []
        self._history_index: int = 0
        self._temp_input: str = ""

    def on_mount(self) -> None:
        super().on_mount()  # type: ignore[no-untyped-call]
        self._update_height()
        self.run_worker(self._load_history())

    def _update_height(self) -> None:
        lines = max(1, min(_MAX_INPUT_HEIGHT, self.wrapped_document.height))
        self.styles.height = lines

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        self._update_height()

    def on_resize(self, _event: events.Resize) -> None:
        self._update_height()

    async def _load_history(self) -> None:
        try:
            db_entries = await asyncio.to_thread(load_past_user_prompts)
        except HistoryError as exc:
            _log.warning("Prompt history unavailable: %s", exc)
            app = cast("OllamaAgentApp", self.app)
            notice = escape(_("Prompt history unavailable: {exc}", exc=exc))
            app.show_system_notice(f"[yellow]⚠ {notice}[/yellow]")
            return
        if not db_entries:
            return
        merged = list(db_entries)
        for entry in self._history:
            if not merged or merged[-1] != entry:
                merged.append(entry)
        added_prefix = len(merged) - len(self._history)
        self._history = merged
        self._history_index += added_prefix

    def add_history_entry(self, entry: str) -> None:
        if not entry or entry.startswith("/"):
            return
        if self._history and self._history[-1] == entry:
            self._history_index = len(self._history)
            self._temp_input = ""
            return
        self._history.append(entry)
        self._history_index = len(self._history)
        self._temp_input = ""

    class Submitted(Message):
        """Emitted when the user submits the input."""

        def __init__(self, input_widget: ReplInput, value: str) -> None:
            super().__init__()
            self.input = input_widget
            self.value = value

    def _navigate_autocomplete(self, key: str, autolist: OptionList) -> None:
        if key == "down":
            if autolist.highlighted is None:
                autolist.highlighted = 0
            elif autolist.highlighted < autolist.option_count - 1:
                autolist.highlighted += 1
        elif key == "up" and autolist.highlighted is not None and autolist.highlighted > 0:
            autolist.highlighted -= 1

    def _handle_autocomplete_key(self, event: events.Key, app: OllamaAgentApp, autolist: OptionList) -> bool:
        if not autolist.display or autolist.option_count == 0:
            return False

        if event.key in ("down", "up", "tab", "escape"):
            event.stop()
            event.prevent_default()
            if event.key in ("down", "up"):
                self._navigate_autocomplete(event.key, autolist)
            elif event.key == "tab" and autolist.highlighted is not None:
                app.accept_completion(autolist.highlighted)
            elif event.key == "escape":
                app.hide_autocomplete()
            return True

        if event.key == "enter" and autolist.highlighted is not None:
            opt = autolist.get_option_at_index(autolist.highlighted)
            if opt and opt.id and is_exact_completion_match(self.text, opt.id):
                app.hide_autocomplete()
                return False
            event.stop()
            event.prevent_default()
            app.accept_completion(autolist.highlighted)
            return True
        return False

    def move_cursor_to_end(self) -> None:
        """Move the text cursor to the end of the last line."""
        lines = self.text.split("\n")
        self.move_cursor((len(lines) - 1, len(lines[-1])))

    def _handle_history_up(self, event: events.Key) -> bool:
        if self.document.line_count > 1:
            row, col = self.cursor_location
            if row > 0:
                return False
            if col > 0:
                self.action_cursor_line_start()
                event.stop()
                event.prevent_default()
                return True
        event.stop()
        event.prevent_default()
        if self._history:
            if self._history_index == len(self._history):
                self._temp_input = self.text
            if self._history_index > 0:
                self._history_index -= 1
                self.text = self._history[self._history_index]
                self.move_cursor_to_end()
        return True

    def _handle_history_down(self, event: events.Key) -> bool:
        if self.document.line_count > 1:
            row, col = self.cursor_location
            last_row = self.document.line_count - 1
            if row < last_row:
                return False
            last_line_len = len(self.document.get_line(last_row))
            if col < last_line_len:
                self.action_cursor_line_end()
                event.stop()
                event.prevent_default()
                return True
        event.stop()
        event.prevent_default()
        if self._history and self._history_index < len(self._history):
            self._history_index += 1
            if self._history_index == len(self._history):
                self.text = self._temp_input
            else:
                self.text = self._history[self._history_index]
            self.move_cursor_to_end()
        return True

    def _handle_history_key(self, event: events.Key) -> bool:
        if event.key == "up":
            return self._handle_history_up(event)
        if event.key == "down":
            return self._handle_history_down(event)
        return False

    def on_key(self, event: events.Key) -> None:
        app = cast("OllamaAgentApp", self.app)
        autolist = app.query_one("#autocomplete-list", OptionList)
        if autolist.display:
            if self._handle_autocomplete_key(event, app, autolist):
                return
        elif self._handle_history_key(event):
            return

        if event.key == "enter":
            row, col = self.cursor_location
            current_line = self.document.get_line(row)
            line_before_cursor = current_line[:col]
            if line_before_cursor.rstrip().endswith("\\"):
                event.stop()
                event.prevent_default()
                idx = line_before_cursor.rfind("\\")
                self.delete((row, idx), (row, col))
                self.insert("\n")
                return

            event.stop()
            event.prevent_default()
            val = self.text.strip()
            if val:
                self.post_message(self.Submitted(self, val))
