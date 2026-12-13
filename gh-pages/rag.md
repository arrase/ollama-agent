# Local RAG Engine — Chat with Your Documents

The **Local RAG (Retrieval-Augmented Generation) Engine** enables `ollama-agent` to search and synthesize answers across your private documentation, source code repositories, PDFs, engineering specs, and structured datasets. Everything runs 100% locally on your machine using Ollama embedding models and an embedded Qdrant engine with native hybrid search—ensuring total privacy, zero external API costs, and no third-party data leaks.

---

## 60-Second Quickstart

Build and query a private hybrid knowledge base in four quick steps:

### 1. Pull an Embedding Model

Download the default local embedding model via Ollama:

```bash
ollama pull embeddinggemma-2:740m
```

!!! tip "Auto-Detected Dimensions & Optional Prefix Templates"
    By default, `rag.embedding_dims` is set to `"auto"`—on `rag create`, Ollama Agent probes Ollama's `/api/embed` endpoint once to measure the model's exact output vector dimensions automatically. Raw `{text}` is embedded by default (`query_prefix: ""`, `document_prefix: ""`); for asymmetric embedding models, configure explicit `rag.query_prefix` and `rag.document_prefix` templates in `settings.yaml` (see [recipes below](#2-optional-embedding-prefix-templates-auto-detected-dimensions-mrl)).

### 2. Create a Knowledge Base

Create an isolated local Qdrant collection for your project:

```bash
ollama-agent rag create my-project
```

### 3. Index Your Documents, Codebase, or PDFs

Recursively index a directory (code, Markdown, PDFs, JSON, CSV, HTML, and config files) with `--dir`:

```bash
ollama-agent rag add my-project ./docs --dir
```

```text
✓ Added 42 files (unchanged: 0, skipped: 0, failed: 0)
```

Re-running the same command later skips unchanged files via SHA-256 hashing. Add `--prune` to remove entries for files deleted from disk:

```bash
ollama-agent rag add my-project ./docs --dir --prune
```

### 4. Query with the Agent

Ask grounded questions directly from the CLI or inside an interactive REPL session:

```bash
# Single-shot command line query
ollama-agent --rag my-project -p "How is error handling implemented across the API layer?"
```

Or launch the interactive REPL with the knowledge base preloaded (or switch databases live via `/rag load my-project` with zero graph reload):

```bash
ollama-agent --rag my-project
```

```text
>>> Where is the authentication middleware configured, and how does token refresh work?
```

The agent inspects the active corpus manifest, invokes `rag_search` with targeted filters or neighbor expansion as needed, and delivers an answer grounded in exact source paths, line ranges, sections, or PDF page numbers.

---

## How Local RAG Works

Local RAG v2 combines structure-aware document ingestion, incremental content-addressed indexing, native local hybrid search (dense cosine + BM25 fused via Reciprocal Rank Fusion), and dynamic per-turn context injection.

```mermaid
flowchart TD
    subgraph Ingestion ["1. Structure-Aware Ingestion & Incremental Indexing"]
        Files["Local Files\n(Code, .md, .pdf, .json, .csv, .html)"] --> Validate["Validate, SHA-256 Hash\n& index_sig Check"]
        Validate -->|"Skip unchanged"| Skip["Unchanged (0 Embed Calls)"]
        Validate -->|"New / modified / settings changed"| Split["Structure-Aware Splitter\n(Code, Fence-Safe MD, PDF Pages, CSV, JSON, HTML)"]
        Split --> Prefix["Optional Prefix Templates\n+ Multi-File Batching (up to 100 chunks/call)"]
        Prefix --> Embed["Ollama /api/embed\n(Auto Probe on Create or MRL dimensions)"]
        Embed --> Qdrant[("Embedded Qdrant Store\n~/.ollama-agent/rag/&lt;db&gt;/\nCosine Vectors + BM25 Text Index + Schema v2")]
    end

    subgraph Retrieval ["2. Dynamic Middleware, Hybrid Retrieval & Context Protection"]
        User["User Prompt"] --> MW["RAGMiddleware (Per Model Call)\n• Dynamic rag_search Gating (Zero Reload)\n• # ACTIVE RAG KNOWLEDGE BASE Manifest\n• # RAG POLICY"]
        MW --> Tool["rag_search Tool\n(filename, extensions, path_prefix, expand_neighbors)"]
        Tool --> Dense["Dense Cosine Prefetch\n(+ Optional MMR & Score Threshold)"]
        Tool --> Lexical["BM25 Lexical Prefetch\n(Native Qdrant TextQuery)"]
        Dense & Lexical --> RRF["RRF Fusion (k=60)\n+ Source Diversity Cap\n+ Single-Call UUID5 Neighbor Expansion"]
        RRF --> Frame["XML &lt;retrieved_chunks&gt; Framing\n& Injection Boundary Escaping"]
        Frame -->|"Fits num_ctx budget"| Inline["Inline Context Return"]
        Frame -->|"Exceeds budget"| Offload["Offload to /agent/artifacts/rag/&lt;batch_id&gt;.md\n(or Inline Truncation in --stealth)"]
        Inline & Offload --> Answer["Grounded Response with Citations"]
    end
```

### 1. Structure-Aware Chunking & Enriched Metadata

Rather than slicing text blindly on fixed character counts, the splitter (`ollama_agent/rag/splitter.py`) adapts to each file's syntax and structure using `chunk_size` (default: `1000` characters) and `chunk_overlap` (default: `200` characters):

* **Python (`.py`)**: Splits cleanly along top-level and indented `class`, `def`, and `async def` definitions (handling both 4-space and tab-indented methods).
* **React / JSX / TSX (`.jsx`, `.tsx`)**: Uses `JSFrameworkTextSplitter` with strict `chunk_size` enforcement.
* **Multi-Language Source Code**: Uses language-aware separators for JavaScript, TypeScript, Go, Rust, C/C++ (`.c`, `.cpp`, `.h`, `.hpp`), Java, Kotlin, reStructuredText (`.rst`), and PowerShell (`.ps1`).
* **Fence-Aware Markdown (`.md`)**: Two-stage parser that never splits inside fenced code blocks (`` ``` `` or `~~~`), preserves code indentation, and tracks active ATX `#`–`####` headings as breadcrumb paths in `section` (for example, `Authentication > Token Refresh`).
* **Native PDF (`.pdf`)**: Pure-Python `pypdf` extraction preserving 1-based `page` numbers per chunk. Encrypted PDFs, image-only/textless PDFs, PDFs over `1,000` pages, and PDFs exceeding `10 MB` of extracted text are rejected with clear errors.
* **JSON (`.json`)**: Structural splitting via `RecursiveJsonSplitter` with `convert_lists=True` (supporting both top-level objects and top-level arrays) and strict `chunk_size` enforcement, falling back safely on malformed or deeply nested JSON.
* **CSV (`.csv`)**: Batches data rows while **repeating the header row** at the top of every chunk so every retrieved snippet stays self-describing, with accurate 1-based line spans.
* **HTML (`.html`)**: Strips `<script>`, `<style>`, and `<noscript>` blocks, extracts clean text grouped by `<h1>`–`<h3>` heading breadcrumbs (`section`), and sub-splits within each section.

Every indexed chunk stores rich payload metadata in Qdrant: `source`, `filename`, `ext`, `chunk_index`, `total_chunks`, `start_index`, `file_hash` (SHA-256), `index_sig` (indexing settings fingerprint), `source_prefixes` (normalized ancestor paths for fast `path_prefix` filter pushdown), and—when applicable—`start_line`, `end_line`, `section`, and `page`.

### 2. Optional Embedding Prefix Templates & Auto-Detected Dimensions (MRL)

By default (`rag.query_prefix: ""` and `rag.document_prefix: ""`), Ollama Agent embeds raw `{text}` with **no hardcoded model-family prefix presets**—staying aligned with its zero-hardcoded-model-tables design and preventing silent retrieval drift across upgrades.

Many retrieval embedding models are trained with asymmetric prefixes distinguishing search queries from indexed documents. Configure `rag.query_prefix` and `rag.document_prefix` explicitly in `~/.ollama-agent/settings.yaml` whenever your model benefits from them:

* **Empty (`""`)**: Defaults to raw `{text}`.
* **Plain strings without `{text}`**: Automatically append `{text}` (for example, `"search_query: "` becomes `"search_query: {text}"`).
* **`{title}` placeholder in `document_prefix`**: Populated automatically with the filename and optional structural section heading (for example, `auth.md (Token Refresh)`).
* **Safe template rendering**: Placeholders are substituted in a single brace-safe, cross-substitution-safe pass, so literal `{...}` braces in source code or `{text}` inside a title never trigger formatting errors or double substitution.

Copy-pasteable prefix recipes for popular Ollama embedding models:

| Model | `rag.query_prefix` | `rag.document_prefix` |
| :--- | :--- | :--- |
| `embeddinggemma-2` / `embeddinggemma` | <code>task: search result &#124; query: {text}</code> | <code>title: {title} &#124; text: {text}</code> |
| `nomic-embed-text` (`v1.5` / `v2-moe`) | `search_query: {text}` | `search_document: {text}` |
| `mxbai-embed-large` | `Represent this sentence for searching relevant passages: {text}` | `""` *(raw)* |
| `snowflake-arctic-embed2` | `query: {text}` | `""` *(raw)* |
| `e5` / `multilingual-e5` *(standard)* | `query: {text}` | `passage: {text}` |
| `qwen3-embedding` | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: {text}` | `""` *(raw)* |
| `bge-m3`, `mxbai-embed-xsmall-v1`, `all-minilm` | `""` *(raw)* | `""` *(raw)* |

*(In `settings.yaml`, wrap values containing `\n`—such as the `qwen3-embedding` recipe—in double quotes so YAML interprets the newline.)*

When `rag.embedding_dims: "auto"` (the default), `rag create` probes Ollama's `/api/embed` endpoint once with a minimal probe token (`"probe"`) to measure the model's exact post-projection output vector dimension. Probing `/api/embed` directly guarantees accurate dimensions even for models whose projection head differs from the GGUF internal hidden size (such as `embeddinggemma-2:740m`, which projects `512` → `768`). If your embedding model supports **Matryoshka Representation Learning (MRL)**—such as `embeddinggemma-2:740m`—set `rag.embedding_dims` to a positive integer (for example, `512`, `256`, or `128`), and Ollama Agent forwards `dimensions` directly to `/api/embed`, letting Ollama enforce native dimension bounds and supported MRL sizes server-side.

### 3. Native Local Hybrid Search, Diversity & Neighbor Expansion

Collections run directly inside an embedded Qdrant instance under `~/.ollama-agent/rag/<db_name>/`—no external database server or Docker container required.

* **Hybrid Mode (`retrieval_mode: "hybrid"`, default)**: Combines a dense cosine vector prefetch with a native Qdrant BM25 full-text prefetch (`TextIndexParams(tokenizer=WORD, lowercase=True, scoring=True)` on `content`), fusing both ranked lists via **Reciprocal Rank Fusion** (`RrfQuery(k=60)`). This captures both conceptual semantics and exact identifiers, error codes, or acronyms.
* **Dense Mode (`"dense"`)**: Pure cosine similarity search over embeddings.
* **Lexical Mode (`"lexical"`)**: Pure Qdrant BM25 keyword search on `content`—requires zero Ollama embedding calls at query time.
* **In-Place Upgrade for Existing v1 Databases**: Loading a database created with an earlier version automatically adds the BM25 payload text index on `content` in place so hybrid and lexical search work immediately without rebuilding.
* **Source Diversity Cap (`max_chunks_per_source`, default `3`)**: Over-fetches candidates (`max(limit * 4, 20)`) and caps results per source file so one verbose document cannot crowd out other relevant files.
* **Optional MMR Diversification (`mmr_diversity`)**: Set between `0.0` and `1.0` to enable Qdrant Maximal Marginal Relevance on dense retrieval and hybrid dense prefetch, balancing relevance against redundancy.
* **Dense Score Threshold (`score_threshold`)**: Optional `0.0`–`1.0` minimum cosine similarity cutoff applied strictly on the dense branch (never on the outer RRF score, whose scale differs from cosine similarity).
* **Metadata Filters**: `rag_search` accepts `filename` (exact filename), `extensions` (e.g., `[".py", ".md"]`), and `path_prefix` (pushed down directly to Qdrant via `source_prefixes` on v2 collections, with exact path-segment fallback on v1 collections).
* **Single-Call Neighbor Expansion**: Set `rag.neighbor_window` (`>= 1`) to automatically expand every hit with adjacent chunks, or let the agent pass `expand_neighbors=True` on `rag_search` on demand. Neighbors are fetched in a single batch `retrieve()` call using deterministic UUID5 point IDs, merged in chunk order with suffix/prefix overlap deduplication, and reported with updated `lines`, `pages`, and `expanded="true"` attributes.

### 4. Dynamic `RAGMiddleware`, Prompt-Injection Safety & Adaptive Offloading

`RAGMiddleware` runs dynamically on every model call for the main agent, the built-in `general-purpose` subagent, and any custom subagent with `use_rag: true`:

* **Zero-Reload Switching**: Loading, unloading, or deleting a database in the REPL (`/rag load`, `/rag unload`, `/rag delete`) takes effect immediately on the very next model turn—with **zero agent graph rebuild and zero MCP server restart**.
* **Dynamic Tool Gating**: When no database is loaded, `RAGMiddleware` strips `rag_search` from the model's tool list so the agent never hallucinates searches against non-existent indexes.
* **Live Corpus Manifest & Policy Injection**: Whenever a database is active, `RAGMiddleware` injects:
  1. `# ACTIVE RAG KNOWLEDGE BASE`: database name, total indexed files and chunks, and up to 20 indexed source paths (cached in memory and invalidated automatically on mutations) so the agent knows what files and `path_prefix` values exist before issuing its first query.
  2. `# RAG POLICY`: grounding rules, untrusted-data boundary guidance, hybrid workspace-vs-RAG heuristics, self-refinement limits (at most 2 retries), and citation requirements. If you author your own `# RAG POLICY` section in `~/.ollama-agent/prompts/instructions.md`, `RAGMiddleware` preserves your custom policy while still injecting the live corpus manifest.
* **Indirect Prompt-Injection Boundary**: `rag_search` (up to `top_k: 50`) wraps hits in structured XML (`<retrieved_chunks><chunk ...>...</chunk></retrieved_chunks>`) and escapes both XML attributes and any embedded `<chunk>` / `<retrieved_chunks>` tags inside document content or queries so retrieved text cannot break out of the data boundary.
* **Adaptive `num_ctx` Offloading & Stealth Mode**: Before returning results inline, `rag_search` checks the formatted payload against an adaptive character budget (`max(4,000, int(num_ctx * 4 * 0.25))`, roughly 25% of the active model's effective context window):
  * **Standard Mode**: Oversized batches are atomically written to `/agent/artifacts/rag/<batch_id>.md` (host `~/.ollama-agent/artifacts/rag/<batch_id>.md`), and the tool returns a compact XML index with 200-character snippets so the agent can selectively inspect relevant passages using `read_file` or `grep`.
  * **Stealth Mode (`-s` / `/stealth on`)**: Disk offloading is disabled completely (zero disk writes). Oversized results are truncated inline to fit the budget with a hint to refine filters or lower `top_k`.

### 5. Incremental Indexing, Multi-File Batching & Schema v2 Safeguards

* **Content-Addressed Incremental Updates**: Each file is hashed with SHA-256 (`file_hash`) and tagged with `index_sig` (a fingerprint of `embedder_model`, `document_prefix`, `chunk_size`, and `chunk_overlap`). Re-indexing skips unchanged files immediately, automatically re-indexes once when any of those settings change, and self-heals partial delete failures by checking stored chunk counts against `total_chunks`.
* **Multi-File Embedding Batching**: Directory ingestion packs chunks across multiple files into batches of up to **100 chunks per `/api/embed` call**, retrying individual files automatically if a non-transport batch error occurs so a single problematic file never fails the entire batch.
* **Safe `--prune` Synchronization**: Passing `--dir --prune` removes indexed chunks for files under the target directory that no longer exist on disk. If directory traversal hits the `2,000`-file cap (`MAX_INDEXED_FILES`), pruning is automatically skipped to prevent accidental deletion of valid entries.
* **Schema v2 Metadata & Model/Prefix Mismatch Warnings**: New collections record schema v2 metadata (`schema_version`, `embedder_model`, `embedding_dims`, `chunk_size`, `chunk_overlap`, `query_prefix`, `document_prefix`). Loading a database whose vector size mismatches explicit `rag.embedding_dims` (or whose active model outputs a different vector size) fails fast. If the stored `embedder_model`, `query_prefix`, or `document_prefix` differs from your current configuration, a clear warning is displayed in CLI commands, REPL `/rag load` and `/rag status`, and as a TUI startup notice banner. Re-running `rag add` refreshes collection metadata and clears the warning once all indexed chunks match the active `index_sig` (including for `query_prefix`-only changes, where unchanged chunks already match `index_sig` and metadata refreshes without re-embedding).

---

## Managing Knowledge Bases (CLI & REPL)

Manage your knowledge bases from your shell or interactively inside the REPL.

### Command Reference Table

| Action | CLI Command | REPL Command | Description |
| :--- | :--- | :--- | :--- |
| **List Knowledge Bases** | `ollama-agent rag list` | `/rag list` | List all local knowledge bases (displays chunk count for the active DB). |
| **Create Knowledge Base** | `ollama-agent rag create <name>` | `/rag create <name>` | Create a new schema v2 Qdrant collection (probing `/api/embed` for dims if `"auto"`). |
| **Index File or Directory** | `ollama-agent rag add <db> <path> [--dir [--prune]]` | `/rag add <path> [--dir [--prune]]` | Incrementally index a file or directory; `--prune` removes deleted files under the directory. |
| **List Indexed Files** | `ollama-agent rag files <db>` | `/rag files` | List every indexed source path and its chunk count in the database. |
| **Remove Indexed File** | `ollama-agent rag remove <db> <path>` | `/rag remove <path>` | Remove all indexed chunks for a specific source file. |
| **Check Status** | — | `/rag status` *(or `/rag`)* | Display the active database name and any model or prefix mismatch warning. |
| **Load into Session** | `ollama-agent --rag <name>` | `/rag load <name>` | Activate a knowledge base instantaneously (zero graph reload in REPL). |
| **Unload from Session** | — | `/rag unload` | Deactivate the current database and hide `rag_search` immediately. |
| **Delete Knowledge Base** | `ollama-agent rag delete <name>` | `/rag delete <name>` | Unload if active and permanently delete the database directory from disk. |

!!! note "Task Execution with RAG"
    Saved tasks also accept `--rag <name>` on the CLI: `ollama-agent task run <task_id> --rag my-project`.

---

### Workflows and Examples

#### Creating, Indexing & Syncing with `--prune`

```bash
# 1. Create a database for API and architecture docs
ollama-agent rag create api-docs

# 2. Add a single file (PDF, Markdown, JSON, source code, etc.)
ollama-agent rag add api-docs ./docs/architecture.pdf

# 3. Recursively index a documentation directory
ollama-agent rag add api-docs ./docs --dir

# 4. Re-sync after editing/deleting files (skips unchanged, prunes deleted)
ollama-agent rag add api-docs ./docs --dir --prune
```

```text
✓ Added 3 files (unchanged: 38, skipped: 0, failed: 0, pruned: 1)
```

Inside the interactive REPL (flags `--dir` and `--prune` can appear in any position after `/rag add`):

```text
>>> /rag create backend
✓ RAG database created: backend
Load it with /rag load backend

>>> /rag load backend
✓ Loaded RAG database: backend

>>> /rag add ./src --dir --prune
✓ Added 35 files (unchanged: 0, skipped: 2, failed: 0, pruned: 0)
```

#### Inspecting Databases and Indexed Files

List all local databases:

```bash
ollama-agent rag list
```

```text
┌──────────────┬────────┬──────────┐
│ Name         │ Chunks │ Status   │
├──────────────┼────────┼──────────┤
│ api-docs     │ -      │          │
│ backend      │ 1420   │ ◀ active │
│ my-project   │ -      │          │
└──────────────┴────────┴──────────┘
```

*(Chunk counts are queried live for the currently active database; inactive databases display `-` to avoid locking unopened Qdrant directories.)*

List every indexed file and chunk count in a database:

=== "CLI"
    ```bash
    ollama-agent rag files backend
    ```

=== "REPL"
    ```text
    >>> /rag files
    ```

```text
┌───────────────────────────────────────┬────────┐
│ Source                                │ Chunks │
├───────────────────────────────────────┼────────┤
│ /home/user/project/src/auth/jwt.py    │ 12     │
│ /home/user/project/src/api/routes.py  │ 19     │
│ /home/user/project/docs/spec.pdf      │ 44     │
└───────────────────────────────────────┴────────┘
```

#### Removing an Indexed Source or Deleting a Database

Remove a single indexed source file without deleting the whole database:

=== "CLI"
    ```bash
    ollama-agent rag remove backend ./src/legacy.py
    ```

=== "REPL"
    ```text
    >>> /rag remove ./src/legacy.py
    ✓ Removed from RAG: ./src/legacy.py (8 chunks)
    ```

Delete an entire knowledge base when no longer needed:

=== "CLI"
    ```bash
    ollama-agent rag delete api-docs
    ```

=== "REPL"
    ```text
    >>> /rag delete api-docs
    ✓ Deleted RAG database: api-docs
    ```

---

### Productivity Features

* **Unambiguous Prefix Matching**: You do not need to type full database names. If you have a database named `my-finance-project`, `/rag load my-fin`, `/rag delete my-fin`, or `ollama-agent --rag my-fin` resolves automatically whenever the prefix is unique.
* **Tab Autocompletion**: In the REPL, pressing <kbd>Tab</kbd> after `/rag ` lists all subcommands, and pressing <kbd>Tab</kbd> after `/rag load ` or `/rag delete ` autocompletes existing database names.
* **Immediate Non-Blocking Inspection**: `/rag`, `/rag status`, `/rag list`, `/rag create`, and `/rag files` are immediate commands in the REPL—they execute right away even while the agent is actively streaming a response.
* **TUI Status Bar & Startup Notices**: When a database is loaded, the REPL header and welcome banner show `RAG: <database-name>`. If a preloaded database triggers an embedder model or prefix mismatch warning, the TUI surfaces an amber warning notice automatically on startup.

---

## Supported File Types & Ingestion Limits

`ollama-agent` indexes common source code, documentation, PDF, web, configuration, and script formats while automatically skipping binaries, symlinks, and build/VCS directories.

### Supported Extensions & Special Filenames

| Category | Supported Extensions / Filenames |
| :--- | :--- |
| **Source Code** | `.py`, `.js`, `.jsx`, `.ts`, `.tsx`, `.go`, `.rs`, `.c`, `.cpp`, `.h`, `.hpp`, `.java`, `.kt`, `.gradle` |
| **Documentation, PDF & Web** | `.pdf`, `.md`, `.txt`, `.rst`, `.html`, `.css` |
| **Configuration & Data** | `.json`, `.yaml`, `.yml`, `.toml`, `.xml`, `.csv`, `.sql`, `.ini`, `.cfg`, `.properties` |
| **Scripts & Shell** | `.sh`, `.bat`, `.ps1` |
| **Special Filenames** *(case-insensitive)* | `Dockerfile`, `Makefile`, `README`, `LICENSE`, `LICENCE`, `CHANGELOG`, `Procfile`, `Justfile`, `Gemfile`, `Rakefile`, `Vagrantfile`, `Containerfile`, `CMakeLists.txt`, `.env.example`, `.gitignore`, `.dockerignore`, `.editorconfig` |

### Directory Exclusions & Safety Limits

| Guardrail | Value / Behavior |
| :--- | :--- |
| **Automatically Excluded Directories** | `.git`, `.venv`, `venv`, `node_modules`, `__pycache__`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `build`, `dist`, `site` |
| **Maximum File Size** (`MAX_RAG_FILE_SIZE`) | `10 MB` (`10,485,760` bytes) — applies to raw file size and extracted PDF text length |
| **Maximum PDF Pages** (`MAX_PDF_PAGES`) | `1,000` pages per PDF file |
| **Maximum Files per Directory Ingest** (`MAX_INDEXED_FILES`) | `2,000` files per `--dir` call (stops cleanly and disables `--prune` if truncated) |
| **Text Encoding** | `utf-8-sig` (UTF-8 with transparent BOM stripping); binary/non-UTF-8 files are safely rejected |
| **Symlinks** | Skipped during recursive directory walks |

!!! warning "PDF Extraction Notes"
    PDF ingestion uses pure-Python `pypdf` and extracts embedded text page by page. Encrypted PDFs and scanned image-only PDFs without an embedded text layer cannot be indexed and are reported as failed files during ingestion.

---

## Configuration Settings (`settings.yaml`)

Customize embedding models, Matryoshka dimensions, hybrid retrieval, diversity, neighbor expansion, and prefix templates under the `rag:` block in `~/.ollama-agent/settings.yaml`:

```yaml
rag:
  rag_dir: "~/.ollama-agent/rag"
  embedder_model: "embeddinggemma-2:740m"
  embedder_base_url: "http://localhost:11434"
  embedding_dims: "auto"
  default_top_k: 5
  chunk_size: 1000
  chunk_overlap: 200
  score_threshold: null
  retrieval_mode: "hybrid"
  max_chunks_per_source: 3
  mmr_diversity: null
  neighbor_window: 0
  query_prefix: ""
  document_prefix: ""
```

### Options Reference

| Option | Type | Default | Validation & Description |
| :--- | :--- | :--- | :--- |
| `rag_dir` | `string` | `~/.ollama-agent/rag` | Non-empty path where embedded Qdrant collections are stored. |
| `embedder_model` | `string` | `embeddinggemma-2:740m` | Ollama embedding model tag used for indexing and queries. |
| `embedder_base_url` | `string` | `http://localhost:11434` | Ollama server endpoint used for `/api/embed`. |
| `embedding_dims` | `int \| "auto"` | `"auto"` | Positive integer or `"auto"`. `"auto"` probes `/api/embed` once on `rag create` to measure output dimensions; a positive integer forwards `dimensions` directly to `/api/embed` for server-side Matryoshka (MRL) truncation. |
| `default_top_k` | `int` | `5` | Must be `> 0`. Default maximum passages returned by `rag_search` (tool max is `50`). |
| `chunk_size` | `int` | `1000` | Must be `> 0`. Target maximum character length per chunk. |
| `chunk_overlap` | `int` | `200` | Must satisfy `0 <= chunk_overlap < chunk_size`. Overlap between consecutive chunks. |
| `score_threshold` | `float \| null` | `null` | `0.0`–`1.0` when set. Minimum cosine similarity cutoff applied to the dense retrieval branch (never on the outer RRF score). |
| `retrieval_mode` | `string` | `"hybrid"` | One of `"hybrid"` (dense + BM25 RRF), `"dense"`, or `"lexical"` (BM25 only). |
| `max_chunks_per_source` | `int` | `3` | Must be `> 0`. Maximum retrieved passages allowed from any single source file per query. |
| `mmr_diversity` | `float \| null` | `null` | `0.0`–`1.0` when set. Enables Qdrant MMR diversification on dense retrieval and hybrid dense prefetch (`0.0` = pure relevance, `1.0` = maximum diversity). |
| `neighbor_window` | `int` | `0` | Must be `>= 0`. Automatically merges `±neighbor_window` adjacent chunks around every hit. Keep `0` to rely on on-demand `expand_neighbors=True`. |
| `query_prefix` | `string` | `""` | Optional query prefix template. Empty embeds raw `{text}`; plain prefixes without `{text}` automatically append `{text}`. |
| `document_prefix` | `string` | `""` | Optional document prefix template. Empty embeds raw `{text}`; supports `{title}` (filename and optional section heading) and `{text}` placeholders. |

See the [Configuration Reference](configuration.md) for full details on global settings.

---

## Multi-Document Research & Subagents

RAG v2 integrates natively with Agent Skills and Specialized Subagents for deep corpus analysis:

* **Built-in `rag-research` Skill**: Automatically discovered from `/system_skills/rag-research/` whenever an `# ACTIVE RAG KNOWLEDGE BASE` is loaded. Guides the agent through inspecting the corpus manifest, decomposing complex questions into focused sub-queries, applying `filename`/`extensions`/`path_prefix` filters and `expand_neighbors=True`, inspecting offloaded `/agent/artifacts/rag/<batch_id>.md` artifacts, and synthesizing deduplicated citations. See [Agent Skills](skills.md#system-skills-vs-user-skills).
* **`general-purpose` Subagent Context Quarantine**: The built-in `general-purpose` subagent automatically receives `RAGMiddleware` and inherits `rag_search` dynamically whenever a database is loaded. For broad multi-document audits, the main agent can delegate noisy search exploration to `general-purpose` so only distilled, cited findings enter your main chat context.
* **Opt-In RAG for Custom Subagents (`use_rag: true`)**: Custom subagents in `settings.yaml` default to `use_rag: false` to keep their tool schemas lean. Add `use_rag: true` to any custom subagent to grant it dynamic `rag_search` + `RAGMiddleware` access whenever a RAG database is loaded (reflected in the `RAG` column of `/agents list`). See [Specialized Subagents](subagents.md).

---

## Pro Tips for High-Accuracy RAG

### 1. Default Embeddings: EmbeddingGemma 2 (740M) & MRL Compression

Ollama Agent defaults to **`embeddinggemma-2:740m`**, built on the Gemma 4 architecture with native **768-dimensional** embeddings, an 8,192-token context window, strong code and multilingual retrieval, and Matryoshka Representation Learning (MRL) support.

* Leave `embedding_dims: "auto"` to probe `/api/embed` on `rag create` for full 768-dimensional accuracy.
* For large corpora where disk space or search latency matters, set `embedding_dims: 256` (or `512`) before creating your database to forward `dimensions` directly to `/api/embed` for server-side MRL truncation.
* For asymmetric models, configure `rag.query_prefix` and `rag.document_prefix` in `settings.yaml` using the [prefix recipes above](#2-optional-embedding-prefix-templates-auto-detected-dimensions-mrl).

Popular Ollama embedding models and their native dimensions (all auto-detected via `/api/embed` when `embedding_dims: "auto"`):

| Model | Native Dimensions | Best Used For |
| :--- | :--- | :--- |
| `embeddinggemma-2:740m` *(Default)* | `768` *(MRL: 128–768)* | High-accuracy code, technical docs, and multilingual retrieval. |
| `embeddinggemma-2:270m` | `768` *(MRL: 128–768)* | Lightweight text/code retrieval with minimal VRAM footprint. |
| `nomic-embed-text` | `768` | General documentation and mixed technical prose. |
| `mxbai-embed-large` | `1024` | Deep semantic search across long-form specifications. |
| `qwen3-embedding` | `1024`–`4096` *(variant)* | High-precision multilingual and instruction-steered retrieval. |
| `bge-m3` | `1024` | Cross-language corpora and dense multilingual search. |

!!! important "Changing Models, Prefixes, or Chunking Settings"
    * Changing **`chunk_size`**, **`chunk_overlap`**, or **`document_prefix`** (or switching to another model with the same vector dimensions) changes the `index_sig` fingerprint—re-run `rag add <db> <path> --dir` to automatically re-index affected files, refresh collection metadata, and clear any mismatch warning.
    * Changing **`query_prefix`** alone triggers a prefix mismatch warning on load; re-running `rag add` refreshes collection metadata and clears the warning without re-embedding unchanged chunks.
    * Switching to a model with **different vector dimensions** requires creating a fresh database (`rag create <new_db>`).

### 2. Tune Hybrid Search & Diversity for Your Corpus

* **Keep `retrieval_mode: "hybrid"`** for almost all codebases and technical documentation—BM25 catches exact function names, error codes, and config keys while dense vectors capture conceptual intent.
* **Use `retrieval_mode: "lexical"`** if you want instant zero-VRAM keyword lookup without running an embedding model during queries.
* **Enable `mmr_diversity: 0.3`–`0.5`** on repetitive corpora (such as changelogs or multi-version specs) to reduce near-duplicate chunks.
* **Keep `neighbor_window: 0`** by default so routine searches stay compact, letting the agent invoke `expand_neighbors=True` selectively when a passage is cut off at a boundary.

### 3. Customize `# RAG POLICY` When Needed

If your organization requires custom citation formatting or specialized retrieval rules, add a `# RAG POLICY` section directly to `~/.ollama-agent/prompts/instructions.md`. When `RAGMiddleware` detects `# RAG POLICY` in the system prompt, it keeps your custom policy verbatim while continuing to inject the live `# ACTIVE RAG KNOWLEDGE BASE` manifest automatically.

---

## Related Documentation

* [CLI & REPL Interface](cli_repl.md) — Complete guide to slash commands, flags, and stealth mode.
* [Configuration Reference](configuration.md) — Full `settings.yaml` schema for `rag`, `subagents`, and `hitl`.
* [Specialized Subagents](subagents.md) — Enabling `use_rag: true` on custom subagents and using `general-purpose`.
* [Agent Skills](skills.md) — Using the built-in `rag-research` skill and authoring custom workflows.
* [Memory & Guidelines](memory.md) — Combining `AGENTS.md`, `MEMORY.md`, episodic search, and RAG.
* [System Architecture](architecture.md) — Deep dive into `RAGMiddleware`, Qdrant hybrid fusion, and artifact offloading.
