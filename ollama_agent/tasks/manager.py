"""Task management utilities."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from ..core import (
    DEFAULT_REASONING_EFFORT,
    atomic_write_text,
    render_prompt_template,
    validate_identifier,
    validate_reasoning_effort,
)
from ..i18n import _
from ..settings.paths import TASKS_DIR

logger = logging.getLogger(__name__)


def _coerce_boolean(name: str, val: object) -> bool:
    """Coerce an input value to bool or raise ValueError."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("true", "1", "yes"):
            return True
        if norm in ("false", "0", "no"):
            return False
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(val)
    raise ValueError(_("Invalid boolean value for input '{name}': {val}", name=name, val=val))


def _coerce_number(name: str, val: object) -> int | float:
    """Coerce an input value to int or float, or raise ValueError."""
    if isinstance(val, bool):
        raise ValueError(_("Invalid number value for input '{name}': {val}", name=name, val=val))
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        try:
            return int(val)
        except ValueError:
            try:
                return float(val)
            except ValueError:
                pass
    raise ValueError(_("Invalid number value for input '{name}': {val}", name=name, val=val))


@dataclass(slots=True)
class TaskInput:
    """Input definition for parameterized task templates."""

    description: str = ""
    default: Any = None
    required: bool = False
    type: str = "string"  # "string", "boolean", "number"

    def coerce(self, name: str, val: object) -> bool | int | float | str:
        """Coerce an input value to the expected type."""
        if self.type == "string":
            return str(val)
        if self.type == "boolean":
            return _coerce_boolean(name, val)
        return _coerce_number(name, val)


_VALID_TASK_INPUT_TYPES = ("string", "boolean", "number")


def _task_input_from_dict(name: str, inp: object, valid_input_keys: set[str]) -> TaskInput:
    """Build a single TaskInput from its persisted mapping form."""
    if not isinstance(inp, dict):
        raise ValueError(_("Invalid input definition for '{name}'", name=name))
    unknown = set(inp) - valid_input_keys
    if unknown:
        raise ValueError(_("Unknown input keys for '{name}': {keys}", name=name, keys=", ".join(sorted(unknown))))
    inp_type = inp.get("type", "string")
    if not isinstance(inp_type, str) or inp_type not in _VALID_TASK_INPUT_TYPES:
        raise ValueError(_("Unsupported input type '{type}' for input '{name}'", type=inp_type, name=name))
    if "required" in inp and not isinstance(inp["required"], bool):
        raise ValueError(_("Invalid input definition for '{name}'", name=name))
    return TaskInput(**inp)


def _task_inputs_from_dict(raw_inputs: object) -> dict[str, TaskInput]:
    """Parse the ``inputs`` mapping of a persisted task, rejecting unknown or malformed entries."""
    if not isinstance(raw_inputs, dict):
        raise ValueError(_("Expected mapping for inputs in Task"))
    valid_input_keys = {f.name for f in fields(TaskInput)}
    return {name: _task_input_from_dict(name, inp, valid_input_keys) for name, inp in raw_inputs.items()}


@dataclass(slots=True)
class Task:
    """A saved task with title, prompt, model, reasoning effort, and inputs."""

    title: str
    prompt: str
    model: str
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    inputs: dict[str, TaskInput] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reasoning_effort = validate_reasoning_effort(self.reasoning_effort)

    @classmethod
    def from_dict(cls, d: object) -> Task:
        if not isinstance(d, dict):
            raise ValueError(_("Expected mapping for Task, got {type_name}", type_name=type(d).__name__))
        # Report a missing key as a domain error instead of a bare KeyError escaping
        # through /task list and taking the TUI down.
        missing = [k for k in ("title", "prompt", "model") if k not in d]
        if missing:
            raise ValueError(_("Task is missing required key(s): {keys}", keys=", ".join(missing)))
        for k in ("title", "prompt", "model"):
            if not isinstance(d[k], str) or not d[k].strip():
                raise ValueError(_("{name} cannot be empty.", name=k))
        if "reasoning_effort" in d and d["reasoning_effort"] is None:
            raise ValueError(_("{name} cannot be empty.", name="reasoning_effort"))
        return cls(
            title=d["title"],
            prompt=d["prompt"],
            model=d["model"],
            reasoning_effort=d.get("reasoning_effort", DEFAULT_REASONING_EFFORT),
            inputs=_task_inputs_from_dict(d["inputs"]) if "inputs" in d else {},
        )

    def render(self, variables: Mapping[str, Any] | None = None) -> str:
        """Render the task prompt template using provided variables."""
        context: dict[str, Any] = dict(variables) if variables else {}
        for name, inp in self.inputs.items():
            if inp.required and name not in context:
                raise ValueError(_("Missing required input: {name}", name=name))
            if name in context:
                context[name] = inp.coerce(name, context[name])
            elif inp.default is not None:
                # Defaults go through coerce() so `default: "5"` with `type: number`
                # does not reach the template as a string.
                context[name] = inp.coerce(name, inp.default)
            else:
                # Optional and absent: render as empty rather than letting
                # StrictUndefined raise UndefinedError on an otherwise valid task.
                context[name] = ""
        return render_prompt_template(self.prompt, context)


class TaskManager:
    """Manages task persistence using YAML files."""

    def __init__(self, tasks_dir: Path = TASKS_DIR) -> None:
        self.base_dir = tasks_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, item_id: str) -> Path:
        valid_id = validate_identifier(item_id, "task_id")
        return (self.base_dir / f"{valid_id}.yaml").resolve()

    def save(self, task_id: str, task: Task, *, overwrite: bool = False) -> str:
        """Save a task and return its ID."""
        path = self._path(task_id)
        if path.exists() and not overwrite:
            raise FileExistsError(_("Task already exists: {task_id}", task_id=path.stem))
        text = yaml.safe_dump(asdict(task), allow_unicode=True)
        atomic_write_text(path, text)
        return path.stem

    def _collect_tasks(self, prefix: str = "") -> list[tuple[str, Task]]:
        """Collect all valid tasks matching *prefix*, skipping corrupt files."""
        tasks: list[tuple[str, Task]] = []
        for path in self.base_dir.glob(f"{prefix}*.yaml"):
            if not path.is_file():
                continue
            try:
                tasks.append((path.stem, self.get(path.stem)))
            except (ValueError, OSError) as exc:
                logger.warning("Skipping unreadable task file %s: %s", path.name, exc)
        return tasks

    def find_matches(self, prefix: str) -> list[tuple[str, Task]]:
        """Return all tasks whose id starts with prefix."""
        prefix = validate_identifier(prefix, "task_id")
        return sorted(self._collect_tasks(prefix), key=lambda x: x[0])

    def get(self, item_id: str) -> Task:
        """Retrieve a task by ID. Raise FileNotFoundError if missing."""
        path = self._path(item_id)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
        return Task.from_dict(raw)

    def delete(self, item_id: str) -> None:
        """Delete a task by ID. Raise FileNotFoundError if missing."""
        self._path(item_id).unlink()

    def list_all(self) -> list[tuple[str, Task]]:
        """List all tasks sorted by title.

        A single corrupt or hand-edited task file (the agent can write these itself)
        must not make ``/task list`` fail with a non-domain error.
        """
        return sorted(self._collect_tasks(), key=lambda x: x[1].title.lower())
