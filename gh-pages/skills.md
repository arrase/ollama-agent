# Agent Skills Standard

**Agent Skills** are modular, self-contained packages of domain knowledge, procedural guidelines, and executable helper scripts that give your agent specialized capabilities on-demand. Built on the open **[Agent Skills specification](https://agentskills.io)**, skills teach your agent specific workflows—from reviewing REST APIs and generating conventional git commits to running automated security audits—without bloating your context window or slowing down inference.

---

## 30-Second Quickstart

You can create, test, and use a skill in under a minute.

### 1. Create a Skill in One Command

```bash
ollama-agent skill create git-commit-helper \
  --description "Generates Conventional Commit messages from staged git diffs. Use when writing commit messages or reviewing git status." \
  --instructions "1. Run git diff --cached. 2. Analyze changes. 3. Format message following conventional commits: <type>(<scope>): <subject>."
```

### 2. Put It to Work

Launch the interactive REPL and ask naturally:

```bash
ollama-agent
```

```text
>>> Please inspect my staged git changes and generate a commit message.
```

The agent automatically detects that your request matches the `git-commit-helper` skill, loads its instructions into memory, runs the necessary git commands, and presents a polished commit message.

---

## How Skills Work: Progressive Disclosure

Traditional AI agents preload every piece of documentation, prompt guideline, and tool definition into the system prompt upfront. This consumes thousands of tokens, bloats response times, and increases model confusion.

`ollama-agent` eliminates this overhead using a token-efficient **3-level progressive disclosure** architecture matching the DeepAgents specification:

```mermaid
flowchart TD
    A["User submits prompt in CLI or REPL"] --> B["Level 1: Metadata (System Prompt)"]
    B --> C{"Does the prompt match any skill description?"}
    C -- "No match" --> D["Execute standard workflow<br/>(Zero extra tokens loaded)"]
    C -- "Match found" --> E["Level 2: Instructions (On-Demand)"]
    E --> F["Read SKILL.md via read_file<br/>(or auto-pinned by /skill create)"]
    F --> G{"Do instructions call for supporting files?"}
    G -- "No" --> I["Deliver tailored, domain-grounded response"]
    G -- "Yes" --> H["Level 3: Resources (On-Demand)"]
    H --> J["Read references/ & assets/ or execute scripts/"]
    J --> I
```

### The Three Levels Explained

1. **Level 1 (Metadata)**:
   - At startup—and automatically reloaded from disk on every new turn (including resumed sessions)—the agent loads only each skill's `name` and `description` from its YAML frontmatter into the system prompt.
   - **Context footprint**: Only a few dozen tokens per skill, keeping the agent lean, fast, and responsive.
2. **Level 2 (Instructions)**:
   - When your request matches a skill's domain, the agent reads the full `SKILL.md` body on demand via `read_file` (or has it pinned automatically for built-in creator commands like `/skill create`).
   - **Context footprint**: Loaded only during the turns where that skill is actively needed.
3. **Level 3 (Resources)**:
   - Optional supporting files under `scripts/`, `references/`, and `assets/` are read or executed only when the loaded `SKILL.md` instructions call for them.
   - **Context footprint**: Zero overhead unless a specific script, reference document, or template is needed.

---

## 2-Minute Guide: Writing Your First Skill

Skills live as standard folders in your home directory at `~/.ollama-agent/skills/`. You can create them using the CLI or simply by saving a folder with a `SKILL.md` file.

### Step 1: Create the Skill Directory

```bash
mkdir -p ~/.ollama-agent/skills/git-commit-helper
```

### Step 2: Write `SKILL.md`

Create `~/.ollama-agent/skills/git-commit-helper/SKILL.md` with standard YAML frontmatter followed by markdown instructions:

```markdown
---
name: git-commit-helper
description: Guides the agent to generate standard Conventional Commit messages from staged git changes. Use whenever writing git commits, reviewing git diffs, or preparing release commits.
---

# Git Conventional Commit Helper

## Overview
Generate concise, high-quality commit messages following the Conventional Commits v1.0.0 specification.

## Step-by-Step Workflow
1. Check staged changes:
   ```bash
   git diff --cached
   ```
2. If no files are staged, check unstaged changes with `git status --short` and notify the user.
3. Analyze the diff and determine the primary change type:
   - `feat`: A new user-facing feature
   - `fix`: A bug fix
   - `docs`: Documentation updates only
   - `refactor`: Code changes that neither fix a bug nor add a feature
   - `perf`: Performance improvements
   - `test`: Adding or correcting tests
   - `chore`: Build tasks, dependency bumps, or tool configuration
4. Format the commit message:
   ```text
   <type>(<scope>): <concise description in imperative mood>

   [optional body explaining why the change was made]

   [optional footer: BREAKING CHANGE or issue references]
   ```
5. Ensure the first line is 72 characters or fewer and does not end with a period.
```

### Step 3: Verify the Skill

Run the CLI command to confirm your skill is registered:

```bash
ollama-agent skill list
```

You will see your new skill listed alongside any built-in system skills.

---

## Skill Directory Structure

Skills can range from simple single-file prompt guidelines to complete automation packages equipped with executable scripts and reference documents:

```text
~/.ollama-agent/skills/<skill-name>/
├── SKILL.md                 # (Mandatory) Metadata frontmatter + agent instructions
├── scripts/                 # (Optional) Python or Bash helper scripts the agent executes
│   └── audit_checker.py
├── references/              # (Optional) Cheatsheets, OpenAPI specs, reference docs
│   └── api_guidelines.md
└── assets/                  # (Optional) Static templates, schemas, boilerplate, fixtures
    └── report_template.md
```

### Directory Elements

| Element | Required | Purpose |
| :--- | :--- | :--- |
| `SKILL.md` | **Yes** | The core definition. Contains YAML frontmatter (`name`, `description`) and concise markdown guidelines (recommended under 500 lines; max 10 MB). |
| `scripts/` | Optional | Deterministic code (Python, Bash) that the agent runs to parse ASTs, execute CLI tools, or process complex data. |
| `references/` | Optional | One-level-deep supplemental documentation, domain guides, or cheatsheets the agent consults on demand. |
| `assets/` | Optional | Static templates, schemas, boilerplate files, or test fixtures referenced by the skill's instructions. |

### `SKILL.md` Frontmatter Specification

The YAML frontmatter at the beginning of `SKILL.md` defines how the agent discovers and activates the skill:

```yaml
---
name: rest-api-reviewer
description: Reviews HTTP API endpoints and OpenAPI schemas against RESTful design standards. Use when reviewing routes, designing endpoints, or checking API conventions.
license: MIT
compatibility: Requires OpenAPI 3.x schemas
metadata:
  version: "1.0.0"
  category: "architecture"
---
```

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | `string` | **Yes** | `1–64` lowercase alphanumeric characters and single hyphens only (`a-z`, `0-9`, `-`; no uppercase, spaces, leading/trailing hyphens, `--`, or underscores). **Must match the parent directory name** (used as the skill ID and for shadowing/overrides). |
| `description` | `string` | **Yes** | Summary of what the skill does and when to activate it (max `1,024` characters). |
| `license` | `string` | No | Optional license identifier or reference for the skill. |
| `compatibility` | `string` | No | Optional environment, tool, or runtime requirements (max `500` characters). |
| `metadata` | `object` | No | Optional custom key-value pairs for organization or workflow tracking. |

!!! tip "Writing Effective Descriptions"
    The `description` field is loaded during Level 1 metadata discovery. Make sure it explicitly states **both** what the skill does and **when** the agent should trigger it (e.g., *"Use when reviewing SQL queries, optimizing indexes, or diagnosing slow query logs."*).

---

## Using & Managing Skills

### Automatic Discovery in Chat

You don't need to specify flags or execute special commands to invoke a skill. Just interact with the agent naturally:

```text
>>> Can you review our user registration endpoint in src/api/routes.py for REST best practices?
```

The agent scans its lightweight metadata index, identifies that the `rest-api-reviewer` skill applies, reads its `SKILL.md` instructions via `read_file`, and evaluates your code against the specified rules. Skills are **automatically reloaded from disk on every new turn** (including resumed sessions), so creating, editing, or deleting a skill takes effect immediately without restarting the REPL.

### System Skills vs. User Skills

`ollama-agent` organizes skills into two distinct categories:

1. **System Skills (`/system_skills/`)**:
   - Built directly into `ollama-agent` and always available out-of-the-box.
   - Core administrative and research utilities:
     - `mcp-configurator`: Guides connecting, configuring, and testing [Model Context Protocol (MCP)](mcp.md) servers.
     - `memory-consolidator`: Reviews recent conversation history via `search_past_conversations` (including full session transcripts via `session_id`), extracts durable preferences and architectural decisions, merges duplicates, and prunes outdated entries in `/agent/MEMORY.md` while strictly excluding secrets or credentials.
     - `rag-research`: Conducts deep multi-document research and cross-file synthesis over an active [Local RAG](rag.md) knowledge base—inspecting `# ACTIVE RAG KNOWLEDGE BASE`, decomposing questions into targeted sub-queries with `filename`/`extensions`/`path_prefix` filters and `expand_neighbors=True`, quarantining broad exploration inside the `general-purpose` subagent, selectively inspecting offloaded `/agent/artifacts/rag/` files, and returning deduplicated citation-backed findings while enforcing the `<retrieved_chunks>` untrusted-data boundary.
     - `skill-creator`: Conversational assistant that interviews you and writes new skills interactively.
     - `task-creator`: Guides authoring and parameterizing reusable [Saved Tasks](tasks.md).
   - Protected as **Read-Only** at the tool level via `FilesystemPermission` (`/system_skills/**`) and cannot be modified or deleted.
2. **User Skills (`~/.ollama-agent/skills/`, mounted at `/skills/`)**:
   - Custom skills created by you or your team.
   - Configured as **Read-Write** (`/skills/**`) via `FilesystemPermission`, making them fully editable, shareable, and removable at any time.

!!! note "Shadowing & Overrides"
    While `/system_skills/**` is protected as **Read-Only** via `FilesystemPermission` and `/skills/**` is **Read-Write**, user skills override (shadow) built-in system skills by matching `name` (which equals the parent directory name). If you create a user skill in `~/.ollama-agent/skills/<name>/` (`/skills/<name>/`) with the same `name` as a system skill (e.g., `skill-creator` or `memory-consolidator`), your custom user version takes precedence on the next turn. If you later delete your custom version, the built-in system skill automatically reactivates.

### Command Reference

Skills can be inspected, created, and managed via either the CLI or the interactive REPL:

| Action | CLI Command | REPL Slash Command | Description |
| :--- | :--- | :--- | :--- |
| **List skills** | `ollama-agent skill list` | `/skill list` *(or `/skill`)* | Displays all installed skills with name and description. |
| **View skill** | `ollama-agent skill show <name>` | `/skill show <name>` | Prints the raw markdown content and instructions of a skill. |
| **Create skill** | `ollama-agent skill create <name> [options]` | `/skill create [<name>]` | Creates a new skill via CLI flags or interactive conversation. |
| **Delete skill** | `ollama-agent skill delete <name>` | `/skill delete <name>` | Deletes a custom user skill directory. |

#### CLI Options for `skill create`

```bash
ollama-agent skill create <name> \
  --description "<Trigger summary>" \
  --instructions "<Markdown body>" \
  [--force]
```

- `<name>`: Unique skill and directory name (`1–64` lowercase alphanumeric characters and single hyphens only, matching `^[a-z0-9]+(-[a-z0-9]+)*$`).
- `--description`: Summary of what the skill does and when to activate it (max `1,024` characters).
- `--instructions`: Markdown body written to `SKILL.md`.
- `--force`: Overwrites an existing user skill with the same name.

#### Interactive Creation in the REPL (`/skill create`)

Inside the REPL, you can let the agent author the skill for you:

```text
>>> /skill create
```

Running `/skill create` automatically pins the built-in `skill-creator` skill instructions for the turn. The agent engages in an interactive dialog, asks about your workflow, determines if helper scripts or supporting files are needed, drafts the `SKILL.md` frontmatter and body, and saves the skill directly into `~/.ollama-agent/skills/`.

!!! tip "Prefix Matching & Autocompletion"
    All commands accepting a skill name support unique prefix matching. For example, `ollama-agent skill show mcp` automatically resolves to `mcp-configurator` if it is the only match. In the REPL, pressing `Tab` after `/skill show ` provides interactive autocompletion.

---

## Practical Real-World Skill Recipes

### Recipe 1: REST API Design Reviewer (Pure Markdown)

Use pure markdown when a skill provides heuristics, architectural standards, review checklists, or code style conventions.

**File location**: `~/.ollama-agent/skills/rest-api-reviewer/SKILL.md`

```markdown
---
name: rest-api-reviewer
description: Enforces RESTful conventions and OpenAPI best practices. Use when reviewing endpoints, modifying API routes, or designing HTTP services.
---

# REST API Design Reviewer

## Purpose
Ensure all API endpoints adhere to modern RESTful architecture, standard HTTP status codes, and predictable JSON response shapes.

## Review Checklist

### 1. URL Path Naming
- Use lowercase, hyphen-separated nouns for URIs: `/api/v1/user-profiles` (not `/getUserProfiles`).
- Use plural nouns for resource collections: `/api/v1/teams`, `/api/v1/teams/{team_id}/members`.
- Avoid verbs in URLs; represent operations with standard HTTP methods (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`).

### 2. HTTP Status Codes
- `200 OK`: Successful retrieval or update returning a body.
- `201 Created`: Resource successfully created via `POST`. Include a `Location` header where possible.
- `204 No Content`: Successful deletion via `DELETE` or action with no response body.
- `400 Bad Request`: Client validation error (missing required fields, malformed payload).
- `401 Unauthorized`: Authentication missing or invalid.
- `403 Forbidden`: Authenticated user lacks permission for the resource.
- `404 Not Found`: Resource ID does not exist.
- `409 Conflict`: Unique constraint violation or conflicting state.

### 3. Error Payload Standards
Enforce RFC 7807 (`application/problem+json`) error bodies:
```json
{
  "type": "https://api.example.com/errors/validation-failed",
  "title": "Validation Failed",
  "status": 400,
  "detail": "Field 'email' must be a valid email address.",
  "invalid_params": [
    {"name": "email", "reason": "Missing @ domain"}
  ]
}
```

### 4. Pagination & Filtering
- Collection endpoints must support `limit` (max 100) and `offset` (or cursor token).
- Metadata response must include `total_count`, `has_more`, and `next_cursor`.
```

---

### Recipe 2: Python Security Audit Helper (Markdown + Helper Script)

When a skill requires deterministic analysis—such as scanning code with Python's Abstract Syntax Tree (AST) or checking regex patterns—pair `SKILL.md` with an executable helper script in `scripts/`.

#### Step 1: Create the Helper Script

**File location**: `~/.ollama-agent/skills/python-security-audit/scripts/scanner.py`

```python
#!/usr/bin/env python3
"""Deterministic AST-based security vulnerability scanner for Python files."""

import ast
import json
import sys
from pathlib import Path

DANGEROUS_CALLS = {
    "eval": "Critical: eval() allows arbitrary code execution",
    "exec": "Critical: exec() allows arbitrary code execution",
}

class SecurityVisitor(ast.NodeVisitor):
    def __init__(self, filename: str):
        self.filename = filename
        self.issues = []

    def visit_Call(self, node: ast.Call):
        # Detect eval() and exec()
        if isinstance(node.func, ast.Name) and node.func.id in DANGEROUS_CALLS:
            self.issues.append({
                "file": self.filename,
                "line": node.lineno,
                "severity": "CRITICAL",
                "message": DANGEROUS_CALLS[node.func.id]
            })

        # Detect subprocess with shell=True
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("Popen", "run", "call", "check_call"):
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    self.issues.append({
                        "file": self.filename,
                        "line": node.lineno,
                        "severity": "HIGH",
                        "message": "Dangerous shell=True detected in subprocess call"
                    })
        self.generic_visit(node)

def scan_target(target_path: Path):
    findings = []
    files = [target_path] if target_path.is_file() else list(target_path.glob("**/*.py"))
    for file_path in files:
        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            visitor = SecurityVisitor(str(file_path))
            visitor.visit(tree)
            findings.extend(visitor.issues)
        except SyntaxError:
            continue
    return findings

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Missing target path"}))
        sys.exit(1)

    target = Path(sys.argv[1])
    results = scan_target(target)
    print(json.dumps(results, indent=2))
```

Make the script executable:

```bash
chmod +x ~/.ollama-agent/skills/python-security-audit/scripts/scanner.py
```

#### Step 2: Create the `SKILL.md` Instructions

**File location**: `~/.ollama-agent/skills/python-security-audit/SKILL.md`

```markdown
---
name: python-security-audit
description: Audits Python code for security vulnerabilities, dangerous calls (eval, exec, shell=True), and unsafe patterns. Use when reviewing security, running audits, or checking code safety.
---

# Python Security Audit

## Overview
Perform static security analysis on Python source files using the embedded deterministic scanner script and synthesize actionable remediation advice.

## Workflow

1. Run the security scanner script against the target file or directory:
   ```bash
   python ~/.ollama-agent/skills/python-security-audit/scripts/scanner.py <target_path>
   ```
2. Parse the JSON output returned by the scanner.
3. If issues are identified:
   - Group findings by severity (`CRITICAL`, `HIGH`, `MEDIUM`).
   - For each finding, display the filename, line number, and explanation of the security risk.
   - Provide a safe, refactored code example showing how to replace the unsafe construct (e.g., using `ast.literal_eval()` instead of `eval()`, or passing argument lists without `shell=True`).
4. If zero issues are identified, report that no common security anti-patterns were found and recommend automated testing or dependency audits (e.g. `pip-audit`).
```

---

## Pro Tips for Writing Great Skills

### 1. When to Use `scripts/` vs. Pure `SKILL.md`

- **Use Pure Markdown (`SKILL.md`)** when the skill deals with:
  - Code review heuristics, style guides, and design patterns.
  - Architectural decisions and trade-off evaluation.
  - Natural language formatting, tone rules, or documentation standards.
- **Add Executable Scripts (`scripts/`)** when the skill deals with:
  - Deterministic calculations, AST analysis, or regex data validation.
  - Interfacing with third-party command-line utilities (`git`, `docker`, `pytest`).
  - Parsing structured formats (JSON, XML, CSV) where token generation would be inefficient or error-prone.

### 2. Craft Precise Trigger Descriptions

The model relies entirely on the `description` field during Level 1 discovery. Avoid vague statements like *"Helpful utilities for coding."* Instead, describe both **scope** and **triggers**:

```yaml
# ❌ Too vague - agent rarely activates this skill
description: Utilities for database development.

# ✅ Clear and actionable - triggers reliably on relevant tasks
description: Generates, validates, and refactors PostgreSQL schema migrations and indexes. Use when writing SQL migrations, altering tables, or debugging slow database queries.
```

### 3. Keep Skills Focused on a Single Domain

A skill that attempts to handle Docker, Python, SQL, and CSS simultaneously becomes unwieldy. Create separate, modular skills (`docker-optimizer`, `python-reviewer`, `sql-migration-helper`). The agent will selectively load only the skill needed for each task.

### 4. Combine Skills with Subagents and Tasks

Skills integrate seamlessly with other `ollama-agent` capabilities:
- **[Specialized Subagents](subagents.md)**: Subagents inherit all registered system and user skills, allowing delegated workers to execute specialized tasks.
- **[Saved Tasks](tasks.md)**: Parameterized prompt routines can invoke skills directly as part of routine automation scripts.
- **[Local RAG Engine](rag.md)**: Skills like the built-in `rag-research` skill orchestrate filtered hybrid retrieval, neighbor expansion, and offloaded artifact inspection over active knowledge bases.
- **[Model Context Protocol (MCP)](mcp.md)**: Skills can document workflows that orchestrate tools exposed by external MCP servers.
