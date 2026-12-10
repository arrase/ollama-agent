"""Skill management utilities following the Agent Skills specification."""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..core import WINDOWS_RESERVED_NAMES, atomic_write_text, require_text
from ..i18n import _
from ..settings.paths import BUILTIN_SKILLS_DIR, SKILLS_DIR

logger = logging.getLogger(__name__)

# Agent Skills specification limits.
_MAX_SKILL_SIZE = 10 * 1024 * 1024
_MAX_SKILL_NAME_LEN = 64
_MAX_SKILL_DESC_LEN = 1024
_MAX_SKILL_COMPAT_LEN = 500
_SKILL_FILENAME = "SKILL.md"
_SYMLINK_SKILL_ERR_MSG = "Skill path must not be a symlink: {path}"

_FRONTMATTER_CLOSE = re.compile(r"^---[ \t]*(?:\r?\n|$)", re.MULTILINE)


@dataclass(slots=True)
class SkillInfo:
    """Parsed metadata and content of a SKILL.md file."""

    name: str
    description: str
    content: str


def _has_valid_skill_chars(value: str) -> bool:
    return all(c == "-" or c.isdigit() or (c.isalpha() and c.islower()) for c in value)


def _is_valid_skill_prefix(prefix: str) -> bool:
    return (
        0 < len(prefix) <= _MAX_SKILL_NAME_LEN
        and not prefix.startswith("-")
        and "--" not in prefix
        and _has_valid_skill_chars(prefix)
    )


def validate_skill_name(name: str) -> str:
    """Validate *name* per the Agent Skills specification (1-64 lowercase alphanumeric and single hyphens)."""
    cleaned = name.strip()
    if not _is_valid_skill_prefix(cleaned) or cleaned.endswith("-") or cleaned.upper() in WINDOWS_RESERVED_NAMES:
        raise ValueError(
            _(
                "Invalid skill name '{name}'. Use 1-64 lowercase letters, digits, and single hyphens.",
                name=cleaned or name,
            )
        )
    return cleaned


def _split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split leading YAML frontmatter from *text*, returning ``(yaml_str, body)``."""
    if not text.startswith("---"):
        return None, text
    first_line_end = text.find("\n")
    if first_line_end == -1 or text[:first_line_end].strip() != "---":
        return None, text
    match = _FRONTMATTER_CLOSE.search(text, first_line_end + 1)
    if not match:
        raise ValueError(_("Unclosed YAML frontmatter"))
    return text[first_line_end + 1 : match.start()], text[match.end() :]


def strip_frontmatter(text: str) -> str:
    """Return the Markdown body of *text* with any leading YAML frontmatter removed."""
    yaml_str, body = _split_frontmatter(text)
    return body.lstrip("\r\n") if yaml_str is not None else text


def _parse_frontmatter(text: str) -> dict[str, Any]:
    """Extract the YAML frontmatter dict from a SKILL.md file."""
    yaml_str, _body = _split_frontmatter(text)
    if yaml_str is None:
        return {}
    try:
        meta = yaml.safe_load(yaml_str)
    except yaml.YAMLError as exc:
        raise ValueError(_("Invalid YAML frontmatter: {exc}", exc=exc)) from exc
    if not isinstance(meta, dict):
        raise ValueError(_("YAML frontmatter must be a mapping"))
    return meta


def _validate_optional_fields(meta: dict[str, Any], skill_file: Path) -> None:
    if "compatibility" in meta and meta["compatibility"] is not None:
        raw_compat = meta["compatibility"]
        if not isinstance(raw_compat, str):
            raise ValueError(_("Skill frontmatter 'compatibility' must be a string: {path}", path=skill_file))
        if len(raw_compat.strip()) > _MAX_SKILL_COMPAT_LEN:
            raise ValueError(_("Skill compatibility exceeds 500 characters: {path}", path=skill_file))


def _extract_required_frontmatter(meta: dict[str, Any], skill_file: Path) -> tuple[str, str]:
    if "name" in meta and "description" in meta:
        raw_name, raw_desc = meta["name"], meta["description"]
        if not isinstance(raw_name, bool) and isinstance(raw_name, (str, int)) and isinstance(raw_desc, str):
            name_str, desc_str = str(raw_name).strip(), raw_desc.strip()
            if name_str and desc_str:
                return name_str, desc_str
    raise ValueError(_("Skill frontmatter must define non-empty 'name' and 'description': {path}", path=skill_file))


def _validate_frontmatter_fields(
    meta: dict[str, Any],
    skill_dir_name: str,
    skill_file: Path,
) -> tuple[str, str]:
    raw_name, description = _extract_required_frontmatter(meta, skill_file)
    name = validate_skill_name(raw_name)
    if name != skill_dir_name:
        raise ValueError(
            _(
                "Skill frontmatter 'name' ({name}) must match directory name ({dir_name}): {path}",
                name=name,
                dir_name=skill_dir_name,
                path=skill_file,
            )
        )
    if len(description) > _MAX_SKILL_DESC_LEN:
        raise ValueError(_("Skill description exceeds 1024 characters: {path}", path=skill_file))
    _validate_optional_fields(meta, skill_file)
    return name, description


def _read_skill(skill_dir: Path) -> SkillInfo:
    """Read and parse the SKILL.md inside *skill_dir*."""
    skill_file = skill_dir / _SKILL_FILENAME
    if skill_file.is_symlink():
        raise ValueError(_(_SYMLINK_SKILL_ERR_MSG, path=skill_file))
    if not skill_file.is_file():
        raise ValueError(_("Missing SKILL.md: {path}", path=skill_dir))
    if skill_file.stat().st_size > _MAX_SKILL_SIZE:
        raise ValueError(_("SKILL.md exceeds 10 MB: {path}", path=skill_file))
    raw = skill_file.read_text(encoding="utf-8")
    meta = _parse_frontmatter(raw)
    name, description = _validate_frontmatter_fields(meta, skill_dir.name, skill_file)
    return SkillInfo(name=name, description=description, content=raw)


def _is_valid_skill_dir(entry: Path, prefix: str) -> bool:
    if entry.is_symlink() or not entry.is_dir() or not entry.name.startswith(prefix):
        return False
    skill_file = entry / _SKILL_FILENAME
    return not skill_file.is_symlink() and skill_file.is_file()


class SkillManager:
    """Manages skills persisted as subdirectories with SKILL.md files."""

    def __init__(
        self,
        skills_dir: Path = SKILLS_DIR,
        builtin_skills_dir: Path = BUILTIN_SKILLS_DIR,
    ) -> None:
        self.base_dir = skills_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.builtin_dir = builtin_skills_dir.resolve()

    def _path(self, item_id: str) -> Path:
        return self.base_dir / validate_skill_name(item_id)

    def _collect_skills(self, prefix: str = "") -> dict[str, SkillInfo]:
        """Collect all skills matching *prefix*, allowing user skills to override built-ins.

        A single malformed ``SKILL.md`` (easy to produce via the skill-creator tool)
        is skipped rather than breaking ``/skill list`` for every other skill.
        """
        skills: dict[str, SkillInfo] = {}
        search_dirs = [d for d in (self.builtin_dir, self.base_dir) if d.is_dir()]
        for directory in search_dirs:
            for d in directory.iterdir():
                if not _is_valid_skill_dir(d, prefix):
                    continue
                try:
                    info = _read_skill(d)
                    skills[info.name] = info
                except (ValueError, OSError) as exc:
                    logger.warning("Skipping invalid skill %s: %s", d.name, exc)
        return skills

    def find_matches(self, prefix: str) -> list[tuple[str, SkillInfo]]:
        """Return all skills whose name starts with *prefix*."""
        cleaned = prefix.strip()
        if not _is_valid_skill_prefix(cleaned):
            raise ValueError(
                _(
                    "Invalid skill name '{name}'. Use 1-64 lowercase letters, digits, and single hyphens.",
                    name=cleaned or prefix,
                )
            )
        return sorted(self._collect_skills(cleaned).items(), key=lambda x: x[0])

    def list_all(self) -> list[tuple[str, SkillInfo]]:
        """List all skills sorted by name."""
        return sorted(self._collect_skills().items(), key=lambda x: x[0])

    def create(
        self,
        name: str,
        *,
        description: str,
        instructions: str,
        overwrite: bool = False,
    ) -> str:
        """Create a skill directory with a SKILL.md and return the skill name."""
        skill_dir = self._path(name)
        clean_name = skill_dir.name
        skill_file = skill_dir / _SKILL_FILENAME
        clean_desc = require_text(description, _("Description"), ValueError)
        if len(clean_desc) > _MAX_SKILL_DESC_LEN:
            raise ValueError(_("Skill description exceeds 1024 characters: {path}", path=skill_file))
        clean_inst = require_text(instructions, _("Instructions"), ValueError)

        if skill_dir.is_symlink():
            raise ValueError(_(_SYMLINK_SKILL_ERR_MSG, path=skill_dir))
        if skill_dir.exists() and not skill_dir.is_dir():
            raise ValueError(_("Skill path exists and is not a directory: {path}", path=skill_dir))
        if skill_dir.is_dir() and not overwrite:
            raise FileExistsError(_("Skill already exists: {skill_id}", skill_id=clean_name))

        frontmatter = yaml.safe_dump(
            {"name": clean_name, "description": clean_desc},
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        ).strip()

        content = f"---\n{frontmatter}\n---\n\n# {clean_name}\n\n{clean_inst}\n"
        if len(content.encode("utf-8")) > _MAX_SKILL_SIZE:
            raise ValueError(_("SKILL.md exceeds 10 MB: {path}", path=skill_file))
        atomic_write_text(skill_file, content)
        return clean_name

    def delete(self, item_id: str) -> None:
        """Delete a skill directory entirely. Raise FileNotFoundError if missing."""
        user_dir = self._path(item_id)
        if user_dir.is_symlink():
            raise ValueError(_(_SYMLINK_SKILL_ERR_MSG, path=user_dir))
        if user_dir.is_dir():
            shutil.rmtree(user_dir)
            return
        if (self.builtin_dir / user_dir.name).is_dir():
            raise ValueError(_("Built-in skills cannot be deleted: {name}", name=user_dir.name))
        raise FileNotFoundError(str(user_dir))
