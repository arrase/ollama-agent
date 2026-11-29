"""Skill management utilities following the Agent Skills specification."""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..core import WINDOWS_RESERVED_NAMES, BaseFileStoreManager, atomic_write_text, require_text
from ..i18n import _
from ..settings.paths import BUILTIN_SKILLS_DIR, SKILLS_DIR

logger = logging.getLogger(__name__)

# Agent Skills specification limits.
_MAX_SKILL_SIZE = 10 * 1024 * 1024
_MAX_SKILL_NAME_LEN = 64
_MAX_SKILL_DESC_LEN = 1024
_MAX_SKILL_COMPAT_LEN = 500
_SKILL_FILENAME = "SKILL.md"

_FRONTMATTER_CLOSE = re.compile(r"^---[ \t]*\r?\n", re.MULTILINE)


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


def _parse_frontmatter(text: str) -> dict[str, Any]:
    """Extract the YAML frontmatter dict from a SKILL.md file."""
    if not text.startswith("---"):
        return {}
    first_line_end = text.find("\n")
    if first_line_end == -1 or text[:first_line_end].strip() != "---":
        return {}
    match = _FRONTMATTER_CLOSE.search(text, first_line_end + 1)
    if not match:
        raise ValueError(_("Unclosed YAML frontmatter"))
    yaml_str = text[first_line_end + 1 : match.start()]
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
    if "name" not in meta or "description" not in meta:
        raise ValueError(_("Skill frontmatter must define non-empty 'name' and 'description': {path}", path=skill_file))
    raw_name, raw_desc = meta["name"], meta["description"]
    if isinstance(raw_name, bool) or not isinstance(raw_name, (str, int)) or not isinstance(raw_desc, str):
        raise ValueError(_("Skill frontmatter must define non-empty 'name' and 'description': {path}", path=skill_file))
    name_str, desc_str = str(raw_name).strip(), raw_desc.strip()
    if not name_str or not desc_str:
        raise ValueError(_("Skill frontmatter must define non-empty 'name' and 'description': {path}", path=skill_file))
    return name_str, desc_str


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
    if not skill_file.is_file():
        raise ValueError(_("Missing SKILL.md: {path}", path=skill_dir))
    if skill_file.stat().st_size > _MAX_SKILL_SIZE:
        raise ValueError(_("SKILL.md exceeds 10 MB: {path}", path=skill_file))
    raw = skill_file.read_text(encoding="utf-8")
    meta = _parse_frontmatter(raw)
    name, description = _validate_frontmatter_fields(meta, skill_dir.name, skill_file)
    return SkillInfo(name=name, description=description, content=raw)


class SkillManager(BaseFileStoreManager[SkillInfo]):
    """Manages skills persisted as subdirectories with SKILL.md files."""

    def __init__(
        self,
        skills_dir: Path = SKILLS_DIR,
        builtin_skills_dir: Path = BUILTIN_SKILLS_DIR,
    ) -> None:
        super().__init__(skills_dir)
        self.builtin_dir = builtin_skills_dir.resolve()

    def _path(self, item_id: str) -> Path:
        valid_name = validate_skill_name(item_id)
        return (self.base_dir / valid_name).resolve()

    def _collect_skills(self, prefix: str = "") -> dict[str, SkillInfo]:
        """Collect all skills matching *prefix*, allowing user skills to override built-ins.

        A single malformed ``SKILL.md`` (easy to produce via the skill-creator tool)
        is skipped rather than breaking ``/skill list`` for every other skill.
        """
        skills: dict[str, SkillInfo] = {}
        search_dirs = [d for d in (self.builtin_dir, self.base_dir) if d.is_dir()]
        for directory in search_dirs:
            for d in directory.iterdir():
                if not d.is_dir() or not d.name.startswith(prefix):
                    continue
                if not (d / _SKILL_FILENAME).is_file():
                    continue
                try:
                    info = _read_skill(d)
                    skills[info.name] = info
                except (ValueError, OSError) as exc:
                    logger.warning("Skipping invalid skill %s: %s", d.name, exc)
        return skills

    def get(self, item_id: str) -> SkillInfo:
        """Load a single skill by name. Raise FileNotFoundError if missing."""
        user_dir = self._path(item_id)
        if user_dir.is_dir():
            return _read_skill(user_dir)
        builtin_skill_dir = self.builtin_dir / user_dir.name
        if builtin_skill_dir.is_dir():
            return _read_skill(builtin_skill_dir)
        raise FileNotFoundError(str(user_dir))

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

        if skill_dir.exists() and not overwrite:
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
        if user_dir.is_dir():
            shutil.rmtree(user_dir)
            return
        if (self.builtin_dir / user_dir.name).is_dir():
            raise ValueError(_("Built-in skills cannot be deleted: {name}", name=user_dir.name))
        raise FileNotFoundError(str(user_dir))
