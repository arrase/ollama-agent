"""Shared skill management commands used by CLI and REPL."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ..core import resolve_from_matches
from ..i18n import _
from .manager import SkillInfo, SkillManager, strip_frontmatter


class SkillError(RuntimeError):
    """Base exception for skill command failures."""


@dataclass
class SkillsContext:
    """Holds shared resources for skill-related commands."""

    console: Console = field(default_factory=Console)
    skill_manager: SkillManager = field(default_factory=SkillManager)

    def resolve_skill(self, name: str) -> tuple[str, SkillInfo]:
        return resolve_from_matches(
            self.skill_manager.find_matches,
            name,
            label=_("Skill"),
            error=SkillError,
        )


def build_skill_creator_prompt(sub_args: Sequence[str]) -> str:
    """Build the system instruction prompt for guided interactive skill creation."""
    info = " ".join(sub_args).strip()
    if info:
        return (
            f"[System Instruction: The user executed '/skill create {info}'. "
            "Use your 'skill-creator' instructions to guide the user, gather requirements, "
            "evaluate whether helper scripts in scripts/ are needed, write the SKILL.md and any scripts "
            "to /skills/<skill-name>/, and confirm when created.]"
        )
    return (
        "[System Instruction: The user executed '/skill create'. "
        "Use your 'skill-creator' instructions to ask what capability or workflow they want to teach "
        "the agent, evaluate whether helper scripts are needed, and guide them step-by-step through "
        "creating the skill in /skills/<skill-name>/.]"
    )


def list_skills(ctx: SkillsContext) -> None:
    """List all skills in the managed directory."""
    if not (skills := ctx.skill_manager.list_all()):
        ctx.console.print(f"[yellow]{_('No skills found.')}[/yellow]")
        return
    table = Table(title=_("Skills"), show_header=True, header_style="bold magenta", expand=True)
    table.add_column(_("Name"), style="cyan", no_wrap=True)
    table.add_column(_("Description"), style="blue", ratio=1)
    for _sid, s in skills:
        table.add_row(escape(s.name), escape(s.description))
    ctx.console.print(table)


def show_skill(ctx: SkillsContext, name: str) -> None:
    """Display the full contents of a skill's SKILL.md."""
    sid, info = ctx.resolve_skill(name)
    body = strip_frontmatter(info.content)
    ctx.console.print(Panel(Markdown(body), title=_("Skill: {sid}", sid=sid), border_style="cyan"))


def create_skill(
    ctx: SkillsContext,
    name: str,
    *,
    description: str,
    instructions: str,
    force: bool = False,
) -> None:
    """Create a new skill."""
    try:
        created = ctx.skill_manager.create(
            name,
            description=description,
            instructions=instructions,
            overwrite=force,
        )
    except FileExistsError as exc:
        raise SkillError(_("Skill already exists: {skill_id} (use --force to overwrite)", skill_id=name)) from exc
    except ValueError as exc:
        raise SkillError(str(exc)) from exc
    ctx.console.print(f"[green]✓ {_('Skill created: {name}', name=escape(created))}[/green]")


def delete_skill(ctx: SkillsContext, name: str) -> None:
    """Delete an existing skill."""
    sid, _info = ctx.resolve_skill(name)
    try:
        ctx.skill_manager.delete(sid)
    except (FileNotFoundError, ValueError) as exc:
        raise SkillError(str(exc)) from exc
    ctx.console.print(f"[green]✓ {_('Skill deleted: {name}', name=escape(sid))}[/green]")
