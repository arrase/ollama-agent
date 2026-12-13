# Configuration & Settings Reference

**Ollama Agent** is designed to be lean and sensible out of the box, but fully customizable when you need fine-grained control. All application settings, model behaviors, runtime security boundaries, context limits, and subagent definitions are managed through a centralized configuration file at `~/.ollama-agent/settings.yaml` and standard shell environment variables.

Whether you are connecting to a remote Ollama server on your local network, unlocking a model's full 128k context window, tuning sampling temperature for precision code generation, or integrating LangSmith tracing, this guide provides complete, practical instructions.

---

## 30-Second Quickstart

Your settings file is created automatically on your first run. You can view, edit, or override settings immediately using standard commands:

=== "Edit Configuration File"

    Open your configuration file in your preferred editor:
    ```bash
    # Open settings with your default terminal editor
    nano ~/.ollama-agent/settings.yaml
    # or: code ~/.ollama-agent/settings.yaml
    ```

=== "CLI Flags (Session Overrides)"

    Override key settings for a single command or REPL session without touching the file:
    ```bash
    # Select model, max context, and high reasoning effort on the fly
    ollama-agent -m "qwen2.5-coder:14b" -c max -e high
    ```

=== "Live REPL Commands"

    Inspect and tune model parameters dynamically while chatting:
    ```text
    /params                          # View active sampling parameters and their sources
    /params set temperature 0.2      # Set temperature (persists to settings.yaml)
    /context max                     # Unlock maximum context window
    ```

=== "Factory Reset"

    Restore fresh default settings or system prompts at any time:
    ```bash
    ollama-agent --config-reset all
    ```

---

## How Configuration Works

Ollama Agent follows a clean, predictable precedence model. When you invoke a prompt or run the REPL, settings resolve in the following order:

```mermaid
flowchart TD
    CLI["CLI Flags<br/><code>-m, -c, -e, -l, -t, --allow-traversal</code><br/><i>(Highest priority for active run)</i>"] --> REPL["Runtime REPL Commands<br/><code>/params set &lt;key&gt; &lt;value&gt;</code>, <code>/context &lt;size&gt;</code><br/><i>(Updates session &amp; saves to settings.yaml)</i>"]
    REPL --> YAML["Configuration File<br/><code>~/.ollama-agent/settings.yaml</code><br/><i>(User defaults across all sessions)</i>"]
    YAML --> META["Model Modelfile / Metadata<br/><i>(Recommended values declared by model creators)</i>"]
    META --> DFLT["Ollama Engine Defaults<br/><i>(Built-in engine fallbacks)</i>"]
```

### Strict Schema Validation

To prevent silent misconfigurations and hard-to-debug typos, Ollama Agent enforces **strict schema validation** on startup:

* Every setting key in `settings.yaml` must match a recognized option.
* If you mistype a key (for example, typing `temprature: 0.7` instead of `temperature: 0.7`), Ollama Agent halts immediately and notifies you with the exact unrecognized key.
* This ensures that any setting you declare is actually applied and active.

---

## Complete Annotated `settings.yaml` Template

Here is a complete, fully documented template for `~/.ollama-agent/settings.yaml`. You can copy this example directly to configure your environment:

```yaml
# ==============================================================================
# Ollama Agent Configuration File
# Location: ~/.ollama-agent/settings.yaml
# ==============================================================================

# ------------------------------------------------------------------------------
# Primary LLM Model Settings
# ------------------------------------------------------------------------------
model:
  # Active Ollama model tag. Must support tool/function calling.
  # If left empty (""), Ollama Agent presents an interactive selector on launch.
  name: "qwen2.5-coder:14b"

  # Base URL of the Ollama server. Change this to connect to a remote Ollama server.
  base_url: "http://localhost:11434"

  # Context window size in tokens (num_ctx).
  # Use an integer (e.g. 16384, 32768) or "max" to automatically unlock the model's full limit.
  context_window: 10000

  # Default reasoning effort for thinking models:
  # "default" automatically uses the model's advertised default level from /api/show.
  # Can also be set to an explicit level supported by the model (e.g. low, high, max) or boolean.
  reasoning_effort: "default"

  # Optional sampling parameter overrides.
  # Leave commented out or unset (null) to automatically inherit recommended values
  # declared in the model's Ollama Modelfile.
  # temperature: 0.7        # Higher = creative/exploratory, lower = deterministic/analytical
  # top_p: 0.9              # Nucleus sampling probability cutoff (0.0 - 1.0)
  # top_k: 40               # Limits token pool to top K candidates
  # min_p: 0.05             # Minimum relative probability threshold (0.0 - 1.0)
  # presence_penalty: 0.0   # Penalizes tokens based on presence in generated output
  # repeat_penalty: 1.1     # Penalizes verbatim repetition of previous tokens

# ------------------------------------------------------------------------------
# Agent Runtime Behavior & Security Policies
# ------------------------------------------------------------------------------
runtime:
  # UI interface language code:
  # en, es, fr, de, it, pt, zh, ja, ru, hi, ko, ar, tr, pl, nl, uk
  # Leave empty ("") to automatically detect from your system locale.
  language: ""

  # Filesystem traversal security policy:
  # false = Sandbox agent to the current working project directory.
  # true  = Allow file tools to read/write anywhere across your OS filesystem.
  allow_traversal: false

  # Tool execution timeout in seconds (covers bash execution and built-in tools).
  builtin_tool_timeout: 30

  # Collapse thinking / reasoning blocks by default in the REPL terminal interface.
  # When true, reasoning traces appear in a tidy expandable card.
  collapse_thinking: true

  # Pass host shell environment variables (PATH, API keys, etc.) to executed commands.
  inherit_env: true

# ------------------------------------------------------------------------------
# RAG (Retrieval-Augmented Generation) Knowledge Base Settings
# ------------------------------------------------------------------------------
rag:
  # Local directory for embedded Qdrant vector databases and persistent indexes.
  rag_dir: "~/.ollama-agent/rag"

  # Ollama model used to generate embeddings for document indexing and queries.
  embedder_model: "embeddinggemma-2:740m"

  # Ollama endpoint used specifically for embeddings generation (/api/embed).
  embedder_base_url: "http://localhost:11434"

  # Embedding dimensionality: "auto" probes /api/embed once on `rag create` to measure
  # output dimensions, or set a positive integer forwarded as `dimensions` to /api/embed (MRL).
  embedding_dims: "auto"

  # Default number of top relevant document chunks retrieved per search query (tool max: 50).
  default_top_k: 5

  # Target maximum document chunk size in characters.
  chunk_size: 1000

  # Character overlap between consecutive chunks (must be >= 0 and < chunk_size).
  chunk_overlap: 200

  # Optional minimum cosine similarity cutoff (0.0 - 1.0) applied strictly to the dense branch
  # (never applied to the outer RRF score in hybrid mode).
  score_threshold: null

  # Retrieval mode: "hybrid" (dense cosine + BM25 fused via RRF k=60), "dense", or "lexical" (BM25 only).
  retrieval_mode: "hybrid"

  # Maximum number of chunks returned from any single source file per query (diversity cap).
  max_chunks_per_source: 3

  # Optional Qdrant Maximal Marginal Relevance diversity factor (0.0 - 1.0) for dense / hybrid dense prefetch.
  mmr_diversity: null

  # Automatic adjacent chunk expansion window (>= 0). Keep 0 to expand on demand via expand_neighbors=True.
  neighbor_window: 0

  # Optional query/document prefix templates (empty defaults to raw `{text}`).
  # Plain strings without `{text}` append `{text}` automatically; `document_prefix` also supports `{title}`.
  query_prefix: ""
  document_prefix: ""

# ------------------------------------------------------------------------------
# Context Injection Limits (@-mentions)
# ------------------------------------------------------------------------------
mentions:
  # Maximum allowed file size for an individual @file mention in bytes (default: 1 MB).
  max_file_size: 1048576

  # Maximum number of files processed during a directory mention (e.g. @src/).
  max_files: 100

  # Maximum cumulative size of all attached files in a single prompt in bytes (default: 10 MB).
  max_total_size: 10485760

  # Maximum autocomplete candidates shown in the REPL dropdown.
  max_completions: 200

# ------------------------------------------------------------------------------
# Human-in-the-Loop (HITL) Approval Policies
# ------------------------------------------------------------------------------
hitl:
  # Per-tool approval overrides (merged over sensitive defaults: execute, write_file, edit_file, delete, and MCP tools).
  # Values: false (skip approval), true (default: approve/edit/reject), or a list of allowed decisions
  # from: approve, edit, reject, respond.
  tools: {}
  #   delete: ["approve", "reject"]
  #   read_only_mcp_tool: false

  # Token-prefix allowlist for `execute` commands that can run without prompting.
  # Commands with shell operators (;, &, |, `, $(, <, >, newlines) always prompt.
  safe_commands: []
  #   - "git status"
  #   - "git diff"
  #   - "pytest"

  # Virtual route paths that trigger approval before reading or writing.
  # Patterns MUST target mounted routes: /agent/, /skills/, /tasks/, /system_skills/, /project/
  interrupt_read_paths: []
  #   - "/agent/MEMORY.md"
  interrupt_write_paths: []
  #   - "/skills/**"

# ------------------------------------------------------------------------------
# Telemetry & Tracing via LangSmith (Optional)
# ------------------------------------------------------------------------------
# langsmith:
#   api_key: "lsv2_pt_your_api_key_here"  # LangSmith API key
#   tracing: true                        # Enable trace recording (true/false)
#   project: "ollama-agent"              # Target project name in LangSmith
#   endpoint: "https://api.smith.langchain.com" # API endpoint URL

# ------------------------------------------------------------------------------
# Specialized Subagents Configuration
# ------------------------------------------------------------------------------
subagents:
  - name: "code-reviewer"
    description: "Specialized subagent for code quality, security audits, and refactoring."
    system_prompt: "You are an expert software engineer and security auditor. Provide rigorous, actionable reviews."
    # Optional model override. Inherits model.name if omitted or empty.
    model: "qwen2.5-coder:14b"
    # Optional context window override. Inherits model.context_window if omitted or 0.
    context_window: 16384
    # Optional dedicated MCP servers attached specifically to this subagent
    mcp_servers:
      - name: "git"
        command: "uvx"
        args: ["mcp-server-git"]
        env:
          GIT_PYTHON_REFRESH: "quiet"
    # Optional per-subagent HITL overrides (merged on top of global hitl.tools)
    interrupt_on: {}
    #   execute: ["approve", "reject"]
    #   git_status: false
    # Opt in to dynamic RAG access (rag_search + RAGMiddleware) whenever a RAG database is loaded.
    use_rag: false
```

---

## Configuration Reference Table

The following table details every configuration key available in `settings.yaml`:

| Section & Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| **`model.name`** | `string` | `""` *(interactive)* | Installed Ollama model tag (must support tool calling). If empty, an interactive picker is displayed on startup. |
| **`model.base_url`** | `string` | `http://localhost:11434` | Ollama server HTTP endpoint. Point to an IP address or hostname to use a remote GPU server. |
| **`model.context_window`** | `int \| string` | `10000` | Context token limit (`num_ctx`). Set to a positive integer or `"max"` to automatically detect model capability. |
| **`model.reasoning_effort`** | `string` | `default` | Default reasoning depth for thinking models (`default`, or model-supported levels such as `low`, `high`, `max`, `true`/`false`). |
| **`model.temperature`** | `float \| null` | `null` *(dynamic)* | Controls generation randomness (0.0 = deterministic, 1.0+ = creative). Resolves from Modelfile if unset. |
| **`model.top_p`** | `float \| null` | `null` *(dynamic)* | Nucleus sampling probability threshold (0.0 to 1.0). Resolves from Modelfile if unset. |
| **`model.top_k`** | `int \| null` | `null` *(dynamic)* | Restricts next token candidate pool to top K tokens. Resolves from Modelfile if unset. |
| **`model.min_p`** | `float \| null` | `null` *(dynamic)* | Minimum probability threshold relative to the most likely token. Resolves from Modelfile if unset. |
| **`model.presence_penalty`** | `float \| null` | `null` *(dynamic)* | Penalizes tokens based on existing presence in text. Resolves from Modelfile if unset. |
| **`model.repeat_penalty`** | `float \| null` | `null` *(dynamic)* | Penalizes repeating identical tokens (`repetition_penalty` supported as alias). Resolves from Modelfile if unset. |
| **`runtime.language`** | `string` | `""` *(auto)* | Interface language (`en`, `es`, `fr`, `de`, `it`, `pt`, `zh`, `ja`, `ru`, `hi`, `ko`, `ar`, `tr`, `pl`, `nl`, `uk`). Auto-detects locale if empty. |
| **`runtime.allow_traversal`** | `boolean` | `false` | When `false`, sandboxes file operations to project root. When `true`, permits system-wide filesystem access. |
| **`runtime.builtin_tool_timeout`** | `int` | `30` | Maximum execution timeout in seconds for shell commands and built-in tools. |
| **`runtime.collapse_thinking`** | `boolean` | `true` | When `true`, collapses reasoning blocks inside an expandable card in the REPL TUI. |
| **`runtime.inherit_env`** | `boolean` | `true` | When `true`, child processes inherit the current host shell environment variables. |
| **`rag.rag_dir`** | `string` | `~/.ollama-agent/rag` | Directory storing embedded Qdrant vector database collections and indexes. |
| **`rag.embedder_model`** | `string` | `embeddinggemma-2:740m` | Ollama embeddings model tag. |
| **`rag.embedder_base_url`** | `string` | `http://localhost:11434` | Ollama server endpoint used for `/api/embed` embeddings requests. |
| **`rag.embedding_dims`** | `int \| "auto"` | `"auto"` | `"auto"` probes `/api/embed` once on `rag create` to measure output vector dimensions; a positive integer forwards `dimensions` directly to `/api/embed` for server-side Matryoshka (MRL) truncation. |
| **`rag.default_top_k`** | `int` | `5` | Default maximum document chunks retrieved per `rag_search` call (must be `> 0`; tool cap is `50`). |
| **`rag.chunk_size`** | `int` | `1000` | Target maximum chunk size in characters for structure-aware document splitting (`> 0`). |
| **`rag.chunk_overlap`** | `int` | `200` | Character overlap between adjacent chunks (`0 <= chunk_overlap < chunk_size`). |
| **`rag.score_threshold`** | `float \| null` | `null` | Optional `0.0`–`1.0` minimum cosine similarity cutoff applied to the dense branch (never applied to outer RRF scores). |
| **`rag.retrieval_mode`** | `string` | `"hybrid"` | Retrieval strategy: `"hybrid"` (dense cosine + BM25 fused via RRF `k=60`), `"dense"`, or `"lexical"` (pure BM25). |
| **`rag.max_chunks_per_source`** | `int` | `3` | Maximum chunks returned from any single source file per query (`> 0`). |
| **`rag.mmr_diversity`** | `float \| null` | `null` | Optional `0.0`–`1.0` Qdrant MMR diversity factor applied to dense retrieval and hybrid dense prefetch. |
| **`rag.neighbor_window`** | `int` | `0` | Adjacent chunk window (`>= 0`) automatically merged around every hit (`0` relies on on-demand `expand_neighbors=True`). |
| **`rag.query_prefix`** | `string` | `""` | Optional query prefix template (`""` embeds raw `{text}`; plain prefixes automatically append `{text}`). See [RAG prefix recipes](rag.md#2-optional-embedding-prefix-templates-auto-detected-dimensions-mrl). |
| **`rag.document_prefix`** | `string` | `""` | Optional document prefix template (`""` embeds raw `{text}`; supports `{title}` and `{text}` placeholders). See [RAG prefix recipes](rag.md#2-optional-embedding-prefix-templates-auto-detected-dimensions-mrl). |
| **`mentions.max_file_size`** | `int` | `1048576` *(1 MB)* | Maximum file size allowed when using `@filename` context injection. |
| **`mentions.max_files`** | `int` | `100` | Maximum number of files attached when using directory mentions (`@src/`). |
| **`mentions.max_total_size`** | `int` | `10485760` *(10 MB)* | Maximum cumulative payload size across all attached files in a prompt. |
| **`mentions.max_completions`** | `int` | `200` | Maximum autocompletion candidates displayed in the REPL `@` dropdown. |
| **`hitl.tools`** | `map[string, bool \| list[string]]` | `{}` | Per-tool HITL approval overrides (`false` to skip, `true` for default decisions, or a non-empty subset of `approve`, `edit`, `reject`, `respond`). |
| **`hitl.safe_commands`** | `list[string]` | `[]` | Token-prefix allowlist of single shell commands for `execute` that run without approval (commands with shell chaining/redirection tokens still prompt). |
| **`hitl.interrupt_read_paths`** | `list[string]` | `[]` | Mounted virtual route patterns (`/agent/`, `/skills/`, `/tasks/`, `/system_skills/`, `/project/`) requiring approval before read operations. |
| **`hitl.interrupt_write_paths`** | `list[string]` | `[]` | Mounted virtual route patterns (`/agent/`, `/skills/`, `/tasks/`, `/system_skills/`, `/project/`) requiring approval before write operations. |
| **`langsmith.api_key`** | `string` | `""` | Optional LangSmith API key for execution tracing. |
| **`langsmith.tracing`** | `boolean` | `false` | Enable or disable LangSmith trace export. |
| **`langsmith.project`** | `string` | `""` | Project name in LangSmith to group traces. |
| **`langsmith.endpoint`** | `string` | `""` | Optional custom LangSmith API endpoint URL (defaults to official cloud endpoint). |
| **`subagents`** | `list` | `[]` | List of specialized subagents with custom models, prompts, context limits, MCP servers, `use_rag` opt-in, and per-subagent `interrupt_on` HITL overrides. |

---

## Model Sampling Parameter Tuning

Sampling hyperparameters dictate how the model selects tokens during generation. Ollama Agent provides full support for fine-tuning these parameters, with intelligent defaults.

### How Parameters Work

* **`temperature` (Float, e.g. `0.2` - `1.0`)**: Controls generation randomness.
    * Use **`0.0 - 0.2`** for deterministic tasks like coding, mathematical logic, and syntax analysis.
    * Use **`0.7 - 0.8`** for general conversation and collaborative brainstorming.
    * Use **`1.0+`** for creative writing and storytelling.
* **`top_p` (Float, `0.0` - `1.0`)**: Nucleus sampling cutoff. Only tokens within the cumulative top `top_p` probability mass are considered. Lowering `top_p` (e.g. `0.85`) cuts off low-probability tails.
* **`top_k` (Integer, e.g. `20` - `100`)**: Caps the candidate token pool to the top K most likely tokens.
* **`min_p` (Float, `0.0` - `1.0`)**: Filters out any token whose probability is less than `min_p` multiplied by the top token's probability. A setting like `0.05` ensures weak candidate tokens are discarded regardless of distribution shape.
* **`repeat_penalty` (Float, e.g. `1.0` - `1.2`)**: Penalizes tokens that have already appeared recently in generation. Helps prevent looping code blocks or repetitive explanations.

### Modelfile Auto-Detection

When you leave sampling parameters commented out or set to `null` in `settings.yaml`, Ollama Agent does **not** force generic hardcoded defaults. Instead:

1. It queries the model's Ollama metadata and parses parameters defined in its **Modelfile** (such as creator-recommended `temperature`, `top_k`, `min_p`, or `repetition_penalty`).
2. If declared by the model creator, those exact recommended parameters are used.
3. If not declared in the Modelfile, Ollama's native backend engine defaults apply naturally.

### Inspecting and Tuning in the REPL

You can inspect the active parameters and adjust them live at any time without leaving your interactive session:

```text
# 1. View active parameters and where they came from
/params
```

The REPL displays a formatted table showing the effective value and its resolution source:

```text
┌────────────────── Active Model Parameters: qwen2.5-coder:14b ──────────────────┐
│ Parameter        │ Effective Value │               Resolved From               │
├──────────────────┼─────────────────┼───────────────────────────────────────────┤
│ temperature      │             0.7 │         Modelfile / Metadata              │
│ top_p            │             0.8 │         Modelfile / Metadata              │
│ top_k            │              20 │         Modelfile / Metadata              │
│ min_p            │            0.05 │         Modelfile / Metadata              │
│ repeat_penalty   │            1.05 │         Modelfile / Metadata              │
└──────────────────┴─────────────────┴───────────────────────────────────────────┘
```

To adjust a parameter for the active session (which also saves it directly to `settings.yaml`):

```text
/params set temperature 0.2
/params set repeat_penalty 1.15
```

The model runtime immediately reloads with your new parameters.

---

## Intelligent Context Window (`num_ctx`) Resolution

By default, standard Ollama server installations restrict instances to a conservative 2,048 tokens unless explicitly told otherwise. This often leads to premature truncation when analyzing medium-sized source files.

Ollama Agent features **intelligent context window resolution** that unlocks the true capacity of your hardware and models:

```mermaid
flowchart TD
    A["Check context_window setting"] --> B{"Explicit integer > 0?"}
    B -- Yes --> C["Use user-configured integer limit<br/>(e.g. 16384, 32768)"]
    B -- "No / 'max' / omitted" --> D["Inspect Ollama Model Metadata"]
    D --> E{"Found context_length in metadata?"}
    E -- Yes --> F["Unlock full model maximum<br/>(e.g. 32768, 65536, 131072)"]
    E -- No --> G{"Declared num_ctx in Modelfile?"}
    G -- Yes --> H["Use declared Modelfile limit"]
    G -- No --> I["Prompt user to set explicit limit"]
```

### Unlocking Maximum Context (`"max"`)

To unlock the maximum context length supported by your model's neural architecture, set:

```yaml
model:
  context_window: "max"
```

When set to `"max"` (or omitted), Ollama Agent queries Ollama's model metadata for architecture tags like `llama.context_length` or `qwen2.context_length` and automatically allocates that full window size.

!!! tip "VRAM Considerations for Large Context Windows"
    Large context windows (e.g. 32,768 or 128,000 tokens) require significant GPU VRAM. If you encounter out-of-memory errors or Ollama offloads too many layers to CPU, set an explicit integer limit that fits your hardware:
    ```yaml
    model:
      context_window: 16384  # Balanced 16k window for 8GB-16GB GPUs
    ```

### Overriding Context Window via CLI

You can easily override the context window for a one-off task using `-c` / `--num-ctx`:

```bash
# Run a large codebase audit with maximum context
ollama-agent -c max -p "Audit all security decorators across @src/"

# Restrict context window to 8,192 tokens to save GPU memory
ollama-agent -c 8192
```

In the interactive REPL, switch your context window at any time using:

```text
/context max
/context 32768
```

---

## Reasoning Effort & Dynamic Thinking Controls

For reasoning and "thinking" models, the `--effort` CLI flag and `model.reasoning_effort` setting govern how deeply the model reasons before returning answers.

### API as the Single Source of Truth

Rather than maintaining hardcoded models or artificial effort mappings, Ollama Agent relies directly on the Ollama API. When inspecting a model via `POST /api/show`, Ollama advertises the model's supported thinking values and default:

```json
{
  "thinking": {
    "values": ["low", "high", "max"],
    "default": "max"
  }
}
```

Ollama Agent dynamically queries this metadata at runtime:

- **`reasoning_effort: "default"` (Default)**: Automatically adopts whichever default thinking level is advertised by the active model (`thinking.default`). When you switch models, Ollama Agent seamlessly adjusts to that model's default without configuration changes.
- **Explicit Levels**: Pass any value advertised in the active model's `thinking.values` (such as `low`, `high`, `max`, or boolean toggles `true` / `false` / `disabled`).
- **Dynamic REPL Autocompletion**: Typing `/effort <Tab>` in the REPL automatically inspects the active model and autocompletes with its exact supported levels, indicating the default.
- **Thinking-Only Models**: For models where thinking is mandatory (where `False` is not included in `thinking.values`), attempting to disable reasoning will log a warning and safely fall back to the model's advertised default.

### Collapsing Traces in the Terminal

To keep thinking traces tidy without cluttering the chat stream:

* **`runtime.collapse_thinking: true` (Default)**: Full thinking traces are received and preserved, but rendered inside a compact, collapsible card in the terminal. You can expand it anytime to inspect the chain of thought.

You can set reasoning effort globally in `settings.yaml`:

```yaml
model:
  reasoning_effort: "default"
```

Or pass it per-command with `-e` / `--effort`:

```bash
ollama-agent -e high -p "Analyze this complex concurrency deadlock issue: @logs/trace.log"
```

---

## Human-in-the-Loop (HITL) Approval Policies

By default, Ollama Agent requires interactive approval before executing sensitive built-in tools—**`execute`**, **`write_file`**, **`edit_file`**, and **`delete`**—as well as any attached **MCP tools**. Each interrupted tool defaults to allowing three decisions: `["approve", "edit", "reject"]`.

You can customize these guardrails globally under the `hitl:` section of `~/.ollama-agent/settings.yaml`, and override them per subagent using `subagents[].interrupt_on`.

### Per-Tool Overrides (`hitl.tools`)

Map any built-in or MCP tool name to one of three values:

* **`false`**: Skip interactive approval for this tool (useful for read-only MCP tools you trust).
* **`true`**: Require approval with the default allowed decisions (`["approve", "edit", "reject"]`).
* **`list[string]`**: Require approval with a specific non-empty subset of allowed decisions from `approve`, `edit`, `reject`, and `respond`. When `respond` is the sole decision (`["respond"]`), the UI opens a direct response input; when `respond` is mixed with other decisions (e.g. `["approve", "reject", "respond"]`), the approval menu includes a **Respond directly (`d`)** option.

```yaml
hitl:
  tools:
    delete: ["approve", "reject"]     # Disallow editing delete arguments
    git_log: false                    # Auto-trust a read-only MCP tool
    read_file: true                   # Explicitly require approval on a built-in tool
```

### Safe Shell Command Prefixes (`hitl.safe_commands`)

List safe single-command prefixes for `execute` that may run without interrupting:

```yaml
hitl:
  safe_commands:
    - "git status"
    - "git diff"
    - "pytest"
```

* Prefixes are matched **token-by-token** using shell tokenization (`shlex`), so `"git status"` matches `git status -s` without matching `git status-evil`.
* Any command containing shell chaining, substitution, or redirection tokens (`;`, `&`, `|`, `` ` ``, `$(`, `<`, `>`, or newlines) is **never** treated as safe and always prompts for approval.

### Path-Based Interrupts (`hitl.interrupt_read_paths` & `hitl.interrupt_write_paths`)

Use `interrupt_read_paths` and `interrupt_write_paths` to enforce `FilesystemPermission(..., mode="interrupt")` on specific files or trees (using exact paths or `/**` suffixes):

```yaml
hitl:
  interrupt_read_paths:
    - "/agent/MEMORY.md"
  interrupt_write_paths:
    - "/skills/**"
    - "/tasks/**"
```

!!! note "Mounted Virtual Routes, Composition & Dynamic Evaluation"
    `interrupt_read_paths` and `interrupt_write_paths` **only target mounted virtual routes**: `/agent/`, `/skills/`, `/tasks/`, `/system_skills/`, and `/project/` (where `/project/` is mounted when a project `AGENTS.md` lives in an ancestor directory above the current working directory). Patterns outside these five prefixes are rejected during startup schema validation.

    * **Composing with `hitl.tools`**: Path rules compose with tool-level overrides—for example, setting `write_file: false` under `hitl.tools` together with `interrupt_write_paths: ["/agent/**"]` auto-approves normal workspace writes while still pausing any write targeting `/agent/**`.
    * **Dynamic runtime behavior**: `interrupt_read_paths` and `interrupt_write_paths` evaluate `yolo_mode` (`-y` / `/yolo`), session-scoped `auto_approved_tools`, and subagent `[<agent_name>]` attribution badges dynamically at runtime without requiring a graph reload.
    * **Read-only protections**: Read-only `deny` paths (`/system_skills/**`, `/agent/AGENTS.md`, `/project/**`) are always blocked directly without prompting for approval, even when YOLO mode is active.

### Per-Subagent Overrides (`subagents[].interrupt_on`)

Each custom subagent can declare an `interrupt_on` mapping using the exact same `bool | list[string]` schema as `hitl.tools`:

```yaml
subagents:
  - name: "code-reviewer"
    description: "Audits code changes and git history."
    system_prompt: "You are a senior code reviewer."
    interrupt_on:
      git_diff: false                 # Trust read-only git_diff inside this subagent
      execute: ["approve", "reject"]  # Allow approve/reject only for shell commands
```

Subagent `interrupt_on` entries are merged on top of global `hitl.tools` (subagent keys take precedence while inheriting all other global overrides and sensitive tool defaults). See [Specialized Subagents](subagents.md#per-subagent-hitl-overrides-interrupt_on) for details.

### Interactive Clarifying Questions (`ask_user`)

In interactive sessions (TUI or TTY CLI), the agent and its subagents also have access to the built-in `ask_user` tool (`allowed_decisions: ["respond"]`) to ask brief clarifying questions when blocked by ambiguity:

* **Interactive mode**: Pauses and prompts for a text answer (blue `Agent Question` prompt in TUI/CLI).
* **YOLO mode (`-y` / `/yolo on`)**: Never pauses execution; `ask_user` returns an autonomous fallback instructing the agent to proceed with reasonable defaults and state its assumptions.
* **Non-interactive (non-TTY) sessions**: Omitted from both the tool list and system prompt so piped/CI invocations never stall waiting for input.

---

## Remote Ollama Servers

You do not need to run Ollama on the same machine as Ollama Agent. If you have a dedicated Linux server or desktop with a powerful GPU on your local network, you can run Ollama Agent locally on your laptop and point it to the remote server.

### 1. Configure the Remote Endpoint in `settings.yaml`

Set `model.base_url` (and `rag.embedder_base_url` if using local RAG) to your remote server's IP address and port:

```yaml
model:
  name: "qwen2.5-coder:32b"
  base_url: "http://192.168.1.100:11434"
  context_window: "max"

rag:
  embedder_base_url: "http://192.168.1.100:11434"
```

!!! warning "`OLLAMA_HOST` Environment Variable Notice"
    Ollama Agent connects to the endpoint specified in `model.base_url` (which defaults to `http://localhost:11434`). The shell environment variable `OLLAMA_HOST` is **not** automatically read; configure your remote endpoint explicitly in `settings.yaml`.

### 2. Ensure Remote Ollama Listens on All Interfaces

By default, Ollama only listens on `127.0.0.1`. On your remote machine, ensure Ollama is configured to listen on `0.0.0.0`:

```bash
# On your remote host (systemd service)
sudo systemctl edit ollama.service

# Add the following lines:
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"

# Save and restart Ollama:
sudo systemctl restart ollama
```

### 3. Verification

Run Ollama Agent on your local machine:

```bash
ollama-agent
```

Ollama Agent connects to the remote host, verifies available models, checks for tool-calling capabilities, and launches seamlessly.

---

## Environment Variables Reference

Ollama Agent respects standard environment variables across telemetry, localization, and tool execution:

| Variable | Scope | Description |
| :--- | :--- | :--- |
| **`LANGSMITH_API_KEY`** | Tracing | API key for LangSmith. Injected automatically from `langsmith.api_key` if configured in `settings.yaml`. |
| **`LANGSMITH_TRACING`** | Tracing | Set to `"true"` to enable trace recording. Injected from `langsmith.tracing` if configured. |
| **`LANGSMITH_PROJECT`** | Tracing | Project name for organizing traces in LangSmith. Injected from `langsmith.project`. |
| **`LANGSMITH_ENDPOINT`** | Tracing | Custom LangSmith endpoint URL (defaults to `https://api.smith.langchain.com`). |
| **`LANGUAGE`, `LC_ALL`, `LC_MESSAGES`, `LANG`** | Localization | Checked in priority order at startup to automatically set interface language when `runtime.language` is unset. |
| **`${VAR}` / `%VAR%`** | MCP & Subagents | Variable substitution pattern resolved against your host environment in `mcp.json` and subagents' `env` maps. |
| **Host Shell Environment** | Tools | When `runtime.inherit_env: true` (default), executed commands inherit your full shell environment (`PATH`, Git credentials, virtual environments). |

---

## System Prompts & Jinja2 Templates

Agent behavior is steered by a unified Jinja2 prompt template located at `~/.ollama-agent/prompts/instructions.md`.

If this file does not exist, Ollama Agent generates it automatically using bundled defaults. When the agent initializes, it dynamically renders the template with context variables:

* `runtime`: Active runtime settings (`allow_traversal`, `builtin_tool_timeout`, `collapse_thinking`, `language`).
* `model`: Model configuration (`name`, `context_window`, `reasoning_effort`, `temperature`).
* `rag`: RAG settings and retrieval parameters (`RAGSettings`).
* `interactive`: Boolean flag indicating whether the session is interactive (controls whether clarifying-question instructions for `ask_user` are included).

!!! note "Dynamic RAG Context & Custom `# RAG POLICY`"
    Active RAG status is injected dynamically on every model call by `RAGMiddleware` (not baked into the static prompt at startup), so `/rag load`, `/rag unload`, and `/rag delete` take effect instantaneously without rebuilding the agent graph. Whenever a database is loaded, `RAGMiddleware` appends an `# ACTIVE RAG KNOWLEDGE BASE` manifest plus a default `# RAG POLICY` block. If you author your own `# RAG POLICY` heading inside `~/.ollama-agent/prompts/instructions.md`, `RAGMiddleware` preserves your custom policy while still injecting the live corpus manifest. *(The legacy `rag_active` and `rag_database` template keys remain defined as `false` / `""` for backward compatibility with older custom templates.)*

### Sandboxing & Traversal Rules

The prompt dynamically adapts to your security policy (`runtime.allow_traversal`):

* When **sandboxed** (`allow_traversal: false`): File tools treat the current working directory as `/`. Operations cannot escape into host system folders.
* When **unrestricted** (`allow_traversal: true`): File tools accept full absolute host paths across your entire machine.

You can toggle traversal on the fly from the CLI:

```bash
# Allow agent to inspect files outside the current folder
ollama-agent --allow-traversal

# Enforce strict project sandboxing
ollama-agent --no-allow-traversal
```

---

## Resetting Configuration

If you ever want to revert customized settings, fix a broken YAML file, or restore default prompt instructions, use the `--config-reset` command-line flag:

```bash
ollama-agent --config-reset <option>
```

| Reset Option | What It Does |
| :--- | :--- |
| **`config-file`** | Re-initializes `~/.ollama-agent/settings.yaml` with clean default settings. Preserves your custom prompt template. |
| **`system-prompt`** | Resets `~/.ollama-agent/prompts/instructions.md` back to the default bundled Jinja2 system prompt. Preserves your settings file. |
| **`all`** | Performs a complete factory reset of both `settings.yaml` and `instructions.md`. |

!!! note "Zero-Interaction Reset"
    Running `ollama-agent --config-reset <option>` executes the reset, prints a confirmation message, and exits immediately. It does not launch the REPL or trigger any prompts.

---

## Practical Recipes

Here are four ready-to-use configuration recipes for common workflows:

### Recipe 1: Precision Coding Machine
Optimized for software engineering, strict syntax adherence, and large codebase analysis:

```yaml
model:
  name: "qwen2.5-coder:14b"
  context_window: "max"
  temperature: 0.1
  top_p: 0.8
  repeat_penalty: 1.1

runtime:
  allow_traversal: false
  builtin_tool_timeout: 60
  collapse_thinking: true

hitl:
  safe_commands:
    - "git status"
    - "git diff"
    - "pytest"
```

### Recipe 2: Remote High-VRAM GPU Workstation
Offloads computation to a dedicated GPU rig on your home or office network:

```yaml
model:
  name: "qwen3.8:27b"
  base_url: "http://192.168.1.150:11434"
  context_window: "max"
  reasoning_effort: "high"

rag:
  embedder_base_url: "http://192.168.1.150:11434"
```

### Recipe 3: Deep Research & Complex Problem Solving
Configured for deep reasoning models like DeepSeek R1:

```yaml
model:
  name: "deepseek-r1:14b"
  context_window: 32768
  reasoning_effort: "high"

runtime:
  collapse_thinking: false  # Keep thinking visible while researching
  builtin_tool_timeout: 90
```

### Recipe 4: Secure Sandboxed Reviewer
Safely inspect untrusted third-party repositories without risk to host files:

```yaml
model:
  name: "qwen2.5-coder:14b"
  context_window: 16384

runtime:
  allow_traversal: false  # Enforce strict project root sandboxing
  inherit_env: false      # Isolate process from host environment variables
  builtin_tool_timeout: 20
```

---

## Pro Tips & Best Practices

1. **Keep Secrets in Environment Variables**: Avoid hardcoding API tokens directly into shared config files. Use `${MY_API_KEY}` syntax in MCP configurations to let Ollama Agent dynamically resolve them from your shell.
2. **Use `-s` / `--stealth` for Sensitive Work**: If you are working on confidential keys or sensitive data that you do not want stored in SQLite session history, launch with `ollama-agent -s`.
3. **Audit Active Parameters Often**: Run `/params` in the REPL whenever you switch models to confirm whether parameters are coming from your settings file or the model's Modelfile.
4. **Combine with Subagents**: Offload repetitive specialized workflows to dedicated subagents configured in your `settings.yaml` (see [Subagents Guide](subagents.md)).

---

## Related Documentation

* [CLI & REPL User Guide](cli_repl.md) — Comprehensive guide to terminal workflows, hotkeys, and slash commands.
* [Model Context Protocol (MCP) Integration](mcp.md) — Connecting external tools, databases, and APIs.
* [Specialized Subagents Guide](subagents.md) — Defining custom agents with isolated prompts and tools.
* [RAG Knowledge Bases](rag.md) — Indexing and searching your local documents.
* [Extending with Skills](skills.md) — Packaging repeatable capabilities for your agent.
