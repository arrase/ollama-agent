---
name: skill-creator
description: Comprehensive guide and best practices for creating new agent skills following the Agent Skills standard. Use whenever creating, scaffolding, or designing a new skill.
---

# Skill Creator

A skill is a modular, self-contained package of capabilities and instructions that extends the agent's abilities. Skills follow the standard Agent Skills specification and reside in `/skills/<skill-name>/` (persisted in `~/.ollama-agent/skills/<skill-name>/`).

## Directory Structure

A skill directory must contain a `SKILL.md` file and may include the three standard optional subdirectories:

```text
/skills/<skill-name>/
├── SKILL.md                 # Required: Frontmatter YAML + concise instructions
├── scripts/                 # Optional: Executable Python or Bash helper scripts
├── references/              # Optional: One-level-deep reference docs, guides, specs
└── assets/                  # Optional: Static templates, schemas, boilerplate, fixtures
```

## Critical Decision: When to Create `scripts/` vs Pure `SKILL.md`

When designing a skill, always evaluate whether helper scripts are needed:

1. **Create Helper Scripts (`scripts/`) when:**
   - The task involves deterministic algorithms, parsing structured formats (JSON, AST, XML, CSV), regex transformations, or data validation.
   - The task performs repetitive Git workflows, CLI tool wrapping, API fetching, or complex file operations.
   - The operation is error-prone or wasteful to do purely through LLM token generation.
   - *Language*: Write modular, self-contained Python scripts (or Bash if simple shell piping is sufficient). Ensure scripts handle errors gracefully and output clear diagnostic messages.

2. **Use Pure Markdown (`SKILL.md`) when:**
   - The skill focuses on reasoning guidelines, architectural reviews, code style heuristics, tone/formatting advice, or general workflow orchestration without deterministic code execution.

## SKILL.md Specification

### 1. Frontmatter (YAML)
Every `SKILL.md` must start with YAML frontmatter:
```yaml
---
name: my-skill-name
description: A clear, concise 1-3 sentence summary of what this skill does and the exact trigger conditions for when the agent should activate it.
license: MIT                  # Optional
compatibility: Requires git   # Optional (max 500 characters)
metadata:                     # Optional key-value pairs
  version: "1.0.0"
---
```

Frontmatter rules (Agent Skills specification):
- **`name`** (Required): `1-64` characters, lowercase alphanumeric with single hyphens only (`a-z`, `0-9`, `-`; no uppercase, spaces, leading/trailing hyphens, `--`, or underscores `_`). **MUST match the parent directory name** (`/skills/<name>/SKILL.md`).
- **`description`** (Required, max `1,024` characters): Explicitly states both **what** the skill does and **when** to activate it, including trigger keywords.
- **`license`** (Optional): License identifier or reference for the skill.
- **`compatibility`** (Optional, max `500` characters): Runtime, tool, or environment requirements.
- **`metadata`** (Optional): Arbitrary key-value pairs for custom tagging or versioning.

> **IMPORTANT (Level 1 Discovery)**: Only `name` and `description` are loaded into the agent's discovery prompt before the full skill content is read. The `description` MUST explicitly state **what** the skill does and **when** the agent should load and follow it.

### 2. Body Structure & Size Guidelines
Keep `SKILL.md` focused and concise (**under 500 lines / ~5,000 tokens**). Move detailed reference material into one-level-deep files under `references/` and static templates or schemas into `assets/`, referencing them with relative paths from the skill root (e.g., `references/api-patterns.md`, `assets/report-template.md`).

Organize the body of `SKILL.md` cleanly:
- `## Overview`: High-level summary of the skill's purpose.
- `## When to Use`: Specific triggers, keywords, file patterns, or scenarios.
- `## Prerequisites & Tools`: Required environment variables, packages, or tools.
- `## Step-by-Step Workflow`: Clear, numbered, deterministic steps for the agent to follow.
- `## Helper Scripts`: If `scripts/` exist, document the exact shell execution commands using the real host path (e.g. `python ~/.ollama-agent/skills/<skill-name>/scripts/<script_name>.py <args>` or via `Host path mappings` in "Shell paths vs. virtual paths"), along with expected parameters and output format. Note that `/skills/<skill-name>/...` is a virtual mount for file tools (`read_file`, `write_file`, `edit_file`, `ls`, `glob`, `grep`), whereas the `execute` shell tool runs on the host filesystem.
- `## References & Assets`: Reference any supporting files in `references/` or `assets/` using relative paths from the skill root (e.g. `references/api-patterns.md`), plus concrete examples and edge cases.

## Interactive Creation Workflow for the Agent

When helping a user create a skill:
1. **Interview & Clarify**: If the user's request lacks details, ask concise clarifying questions in the language of the conversation about the goal, target tools, language preferences, and whether helper scripts are needed.
2. **Determine Structure**: Decide on the skill `name` (`1-64` characters, lowercase alphanumeric and single hyphens only, matching the parent directory name), a trigger-rich `description` (<= 1,024 characters), any optional frontmatter (`license`, `compatibility`, `metadata`), and whether `scripts/`, `references/`, or `assets/` are required.
3. **Draft & Create Files**: Use `write_file` to write:
   - `/skills/<skill-name>/SKILL.md`
   - Any necessary `/skills/<skill-name>/scripts/<script_name>.py`, `/skills/<skill-name>/references/<doc>.md`, or `/skills/<skill-name>/assets/<file>`
4. **Confirm**: Report the created skill name and summarize the files created and how the skill will assist future tasks.
