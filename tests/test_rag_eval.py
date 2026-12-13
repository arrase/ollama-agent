"""Deterministic offline RAG quality and regression evaluation suite."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import ollama
import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from ollama_agent.rag.embeddings import ResolvedEmbeddingSpec
from ollama_agent.rag.manager import RAGManager
from ollama_agent.settings import RAGSettings

_EMBEDDER_MODEL = "embeddinggemma-2:740m"
_TOKEN_RE = re.compile(r"[a-z0-9_-]+")
_DOC_PREFIX_SEP = " | text: "
_QUERY_PREFIX_SEP = " | query: "

# Conceptual synonym vocabularies only. Exact compound identifiers (error codes,
# CLI flags, snake_case config keys, CSV tier IDs) are deliberately excluded so
# dense vectors cannot cheat on lexical-only queries.
_TOPIC_AXES: tuple[frozenset[str], ...] = (
    # 0: credential renewal & token lifecycle
    frozenset(
        {
            "auth",
            "authentication",
            "bearer",
            "clock",
            "credential",
            "credentials",
            "drift",
            "expire",
            "expired",
            "expiry",
            "jwt",
            "oauth",
            "refresh",
            "renew",
            "renewal",
            "renewed",
            "revoke",
            "revocation",
            "rotate",
            "rotation",
            "session",
            "signing",
            "token",
            "tokens",
        }
    ),
    # 1: database connection pooling & idle reaper
    frozenset(
        {
            "acquire",
            "checkout",
            "cleanup",
            "connection",
            "connections",
            "database",
            "evict",
            "eviction",
            "healthcheck",
            "idle",
            "keepalive",
            "lifetime",
            "liveness",
            "pool",
            "pooling",
            "postgres",
            "postgresql",
            "reaper",
            "socket",
            "sockets",
            "strategy",
        }
    ),
    # 2: CLI startup flags & runtime overrides
    frozenset(
        {
            "argparse",
            "argument",
            "arguments",
            "bootstrap",
            "cli",
            "command",
            "flag",
            "flags",
            "line",
            "option",
            "options",
            "override",
            "overrides",
            "parser",
            "runtime",
            "server",
            "startup",
        }
    ),
    # 3: API gateway & ingress proxy routing
    frozenset(
        {
            "architecture",
            "downstream",
            "envoy",
            "gateway",
            "ingress",
            "mesh",
            "microservice",
            "microservices",
            "mtls",
            "proxy",
            "route",
            "routing",
            "topology",
            "upstream",
        }
    ),
    # 4: Redis write-through caching
    frozenset(
        {
            "cache",
            "cached",
            "caching",
            "ephemeral",
            "expiration",
            "invalidation",
            "lookup",
            "memoize",
            "profile",
            "redis",
            "ttl",
            "write-through",
        }
    ),
    # 5: database failover & replica promotion runbook
    frozenset(
        {
            "cutover",
            "degraded",
            "drain",
            "draining",
            "failover",
            "incident",
            "outage",
            "playbook",
            "primary",
            "promote",
            "promotion",
            "quorum",
            "recovery",
            "replica",
            "standby",
            "switchover",
        }
    ),
    # 6: canary rollout & rollback procedures
    frozenset(
        {
            "abort",
            "canary",
            "commander",
            "freeze",
            "helm",
            "latency",
            "manifest",
            "p99",
            "prerequisite",
            "revision",
            "rollback",
            "rollout",
            "snapshot",
            "traffic",
            "verification",
        }
    ),
    # 7: API rate limits & throttling quotas
    frozenset(
        {
            "429",
            "api",
            "backoff",
            "bucket",
            "burst",
            "capacity",
            "endpoint",
            "endpoints",
            "http",
            "limit",
            "limits",
            "limiting",
            "quota",
            "quotas",
            "rate",
            "throttle",
            "throttling",
            "window",
        }
    ),
    # 8: SLA tiers, uptime guarantees & credit policy
    frozenset(
        {
            "availability",
            "bronze",
            "channel",
            "contract",
            "credit",
            "credits",
            "gold",
            "guarantee",
            "guaranteed",
            "p1",
            "platinum",
            "response",
            "silver",
            "sla",
            "subscription",
            "support",
            "tier",
            "tiers",
            "uptime",
        }
    ),
    # 9: billing, invoices & workspace onboarding FAQ
    frozenset(
        {
            "billing",
            "customer",
            "faq",
            "invoice",
            "invoices",
            "license",
            "licensing",
            "onboarding",
            "saml",
            "sandbox",
            "schedule",
            "seat",
            "seats",
            "sso",
            "trial",
            "workspace",
        }
    ),
    # 10: webhooks, HMAC signatures & SDK retries FAQ
    frozenset(
        {
            "callback",
            "callbacks",
            "delivery",
            "exponential",
            "hmac",
            "idempotency",
            "payload",
            "retries",
            "retry",
            "sdk",
            "signature",
            "signatures",
            "signed",
            "webhook",
            "webhooks",
        }
    ),
    # 11: compliance handbook page 1 — scope & data classification
    frozenset(
        {
            "classification",
            "compliance",
            "confidential",
            "controller",
            "data",
            "gdpr",
            "governance",
            "handbook",
            "obligations",
            "pii",
            "restricted",
            "scope",
            "soc2",
        }
    ),
    # 12: compliance handbook page 2 — audit retention policy
    frozenset(
        {
            "archive",
            "audit",
            "auditing",
            "checksum",
            "checksums",
            "immutable",
            "inspection",
            "ledger",
            "log",
            "logs",
            "period",
            "policy",
            "preservation",
            "regulator",
            "regulatory",
            "retention",
            "tamper",
            "worm",
            "years",
        }
    ),
    # 13: compliance handbook page 3 — breach disclosure & KMS key custody
    frozenset(
        {
            "72",
            "aes",
            "breach",
            "cipher",
            "cryptographic",
            "custody",
            "disclosure",
            "encryption",
            "hsm",
            "key",
            "keys",
            "kms",
            "notification",
            "quarterly",
            "timeline",
            "vendor",
        }
    ),
)

_HASH_DIMS = 8
_EMBEDDING_DIMS = len(_TOPIC_AXES) + _HASH_DIMS
_CSV_HEADER = "tier_code,uptime_guarantee,p1_response_minutes,support_channel,credit_policy,notes"
_HTML_CSS_SENTINEL = "css_noise_sentinel_z99"
_HTML_JS_SENTINEL = "js_noise_sentinel_x88"

_PDF_PAGES: tuple[tuple[str, ...], ...] = (
    (
        "Compliance Handbook - Section 1: Governance and Data Classification",
        "All customer workspaces fall under annual SOC2 readiness and GDPR controller obligations.",
        "Information assets are partitioned into public, confidential, and restricted PII classification tiers.",
        "Data owners review access inventories semi-annually under enterprise governance scope.",
    ),
    (
        "Compliance Handbook - Section 2: Audit Trail and Retention Policy",
        "The mandatory audit retention period is seven years in immutable WORM ledger storage.",
        "Every audit log archive carries SHA-256 cryptographic checksums for tamper-evident regulatory inspection.",
        "Automated preservation checks validate log integrity weekly against external regulator requirements.",
    ),
    (
        "Compliance Handbook - Section 3: Breach Notification and Key Custody",
        "Confirmed security incidents require customer and regulator breach disclosure within 72 hours.",
        "Sensitive payloads use AES encryption at rest backed by HSM cryptographic key custody in KMS.",
        "Master encryption keys undergo quarterly rotation alongside vendor security attestation reviews.",
    ),
)


# ---------------------------------------------------------------------------
# IR metric helpers
# ---------------------------------------------------------------------------


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Compute Recall@k over unique retrieved IDs in the top-k results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    relevant = set(relevant_ids)
    hits = set(retrieved_ids[:k]) & relevant
    return len(hits) / len(relevant)


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Compute Reciprocal Rank@k (1 / 1-based rank of first relevant hit, else 0.0)."""
    if k <= 0 or not relevant_ids:
        return 0.0
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Compute binary-relevance NDCG@k, crediting each relevant ID at most once."""
    if k <= 0 or not relevant_ids:
        return 0.0
    relevant = set(relevant_ids)
    seen: set[str] = set()
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


# ---------------------------------------------------------------------------
# Deterministic synthetic semantic embedder
# ---------------------------------------------------------------------------


def _strip_prefix(raw_text: str) -> str:
    """Extract unprefixed body text from EmbeddingGemma document/query templates."""
    if _DOC_PREFIX_SEP in raw_text:
        return raw_text.split(_DOC_PREFIX_SEP, 1)[1]
    if _QUERY_PREFIX_SEP in raw_text:
        return raw_text.split(_QUERY_PREFIX_SEP, 1)[1]
    return raw_text


def _hash_subspace(text: str) -> list[float]:
    """Deterministic unit vector in the non-semantic background subspace."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [(digest[i] / 127.5) - 1.0 for i in range(_HASH_DIMS)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


def _project_topic_vector(raw_text: str) -> list[float]:
    """Project conceptual synonyms onto semantic axes plus a low-amplitude background subspace."""
    body = _strip_prefix(raw_text)
    tokens = _TOKEN_RE.findall(body.lower())
    topic = [math.log1p(sum(1 for tok in tokens if tok in vocab)) for vocab in _TOPIC_AXES]
    topic_norm = math.sqrt(sum(v * v for v in topic))
    bg = _hash_subspace(body)
    if topic_norm == 0.0:
        return [0.0] * len(_TOPIC_AXES) + bg
    combined = [v / topic_norm for v in topic] + [0.15 * v for v in bg]
    total_norm = math.sqrt(sum(v * v for v in combined))
    return [v / total_norm for v in combined]


class _SyntheticOllamaClient:
    """Offline deterministic Ollama AsyncClient drop-in recording exact formatted inputs."""

    def __init__(self) -> None:
        self.models_seen: set[str] = set()
        self.document_inputs: list[str] = []
        self.query_inputs: list[str] = []
        self.other_inputs: list[str] = []

    async def embed(
        self,
        *,
        model: str,
        input: Sequence[str],  # noqa: A002 - matches ollama.AsyncClient.embed signature
        dimensions: int | None = None,
    ) -> SimpleNamespace:
        _ = dimensions
        self.models_seen.add(model)
        vectors: list[list[float]] = []
        for text in input:
            if text.startswith("title: ") and _DOC_PREFIX_SEP in text:
                self.document_inputs.append(text)
            elif text.startswith("task: search result | query: "):
                self.query_inputs.append(text)
            else:
                self.other_inputs.append(text)
            vectors.append(_project_topic_vector(text))
        return SimpleNamespace(embeddings=vectors)

    async def close(self) -> None:
        """No-op async close matching ollama.AsyncClient."""


# ---------------------------------------------------------------------------
# Multi-format corpus builder
# ---------------------------------------------------------------------------


def _build_pdf_bytes(pages: Sequence[Sequence[str]]) -> bytes:
    """Build a multi-page PDF with standard Helvetica Type1 font streams."""
    writer = PdfWriter()
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        ops = ["BT", "/F1 11 Tf", "16 TL", "72 740 Td"]
        for idx, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = stream
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _write_python_files(root: Path) -> None:
    token_service = root / "src/auth/token_service.py"
    token_service.parent.mkdir(parents=True, exist_ok=True)
    token_service.write_text(
        '"""JWT credential verification, session renewal, and token rotation service."""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "MAX_CLOCK_SKEW_SECONDS = 30\n"
        'ERR_TOKEN_SKEW_409 = "ERR_TOKEN_SKEW_409"\n'
        "\n"
        "\n"
        "class TokenValidationError(RuntimeError):\n"
        '    """Raised when a signed bearer token fails expiry or clock drift checks."""\n'
        "\n"
        "\n"
        "def verify_jwt_signature(claims: dict[str, int], now_epoch: int) -> None:\n"
        '    """Validate OAuth JWT signing timestamps and reject excessive device clock drift."""\n'
        '    skew = abs(claims["iat"] - now_epoch)\n'
        "    if skew > MAX_CLOCK_SKEW_SECONDS:\n"
        '        raise TokenValidationError(f"{ERR_TOKEN_SKEW_409}: clock drift {skew}s exceeds tolerance")\n'
        "\n"
        "\n"
        "async def refresh_access_token(session_store: object, refresh_token: str) -> dict[str, str]:\n"
        '    """Renew expired bearer credentials with one-time JWT rotation and session refresh."""\n'
        "    record = await session_store.lookup_refresh_record(refresh_token)\n"
        '    if record["revoked"]:\n'
        '        await revoke_session_family(session_store, record["family_id"])\n'
        '        raise TokenValidationError("Compromised credential family revoked during renewal")\n'
        "    rotated = await session_store.rotate_jwt_session(record)\n"
        '    return {"access_token": rotated["jwt"], "refresh_token": rotated["next_refresh"]}\n'
        "\n"
        "\n"
        "async def revoke_session_family(session_store: object, family_id: str) -> int:\n"
        '    """Revoke every active OAuth token belonging to a compromised signing family."""\n'
        "    return int(await session_store.mark_family_revoked(family_id))\n",
        encoding="utf-8",
    )

    pool_file = root / "src/db/pool.py"
    pool_file.parent.mkdir(parents=True, exist_ok=True)
    pool_file.write_text(
        '"""Asynchronous PostgreSQL connection pooling, healthchecks, and idle eviction."""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        'ERR_POOL_EXHAUSTED_503 = "ERR_POOL_EXHAUSTED_503"\n'
        "\n"
        "\n"
        "class PoolExhaustedError(RuntimeError):\n"
        '    """Raised when database connection checkout wait queues saturate."""\n'
        "\n"
        "\n"
        "class AsyncConnectionPool:\n"
        '    """Bounded PostgreSQL connection pooling strategy with liveness probes and reaper."""\n'
        "\n"
        "    def __init__(self, dsn: str, min_size: int = 4, max_size: int = 32) -> None:\n"
        '        """Initialize PostgreSQL connection pool sizing and idle socket queue."""\n'
        "        self.dsn = dsn\n"
        "        self.min_size = min_size\n"
        "        self.max_size = max_size\n"
        "        self._idle: list[object] = []\n"
        "\n"
        "    async def acquire_connection(self, timeout_ms: int = 2500) -> object:\n"
        '        """Acquire a healthy pooled PostgreSQL socket and verify liveness via keepalive."""\n'
        "        if not self._idle:\n"
        '            raise PoolExhaustedError(f"{ERR_POOL_EXHAUSTED_503}: wait exceeded {timeout_ms}ms")\n'
        "        conn = self._idle.pop()\n"
        "        await conn.healthcheck_ping()\n"
        "        return conn\n"
        "\n"
        "    async def evict_idle_connections(self, idle_timeout_seconds: int) -> int:\n"
        '        """Background reaper strategy closing stale idle database sockets past lifetime."""\n'
        "        evicted = [c for c in self._idle if c.idle_seconds > idle_timeout_seconds]\n"
        "        for conn in evicted:\n"
        "            await conn.close()\n"
        "        return len(evicted)\n"
        "\n"
        "    async def drain_and_failover(self, standby_dsn: str) -> None:\n"
        '        """Drain active connections and switch traffic to the promoted standby replica."""\n'
        "        for conn in self._idle:\n"
        "            await conn.drain_safely()\n"
        "        self.dsn = standby_dsn\n",
        encoding="utf-8",
    )

    flags_file = root / "src/cli/flags.py"
    flags_file.parent.mkdir(parents=True, exist_ok=True)
    flags_file.write_text(
        '"""Command-line argument parser for server bootstrap and runtime overrides."""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import argparse\n"
        "from dataclasses import dataclass\n"
        "\n"
        "\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class RuntimeFlags:\n"
        '    """Typed CLI option values parsed at server startup."""\n'
        "\n"
        "    max_pool_idle_ms: int\n"
        "    jwt_leeway_seconds: int\n"
        "    webhook_hmac_window_sec: int\n"
        "\n"
        "\n"
        "def build_argument_parser() -> argparse.ArgumentParser:\n"
        '    """Build argparse CLI startup flags for server runtime option overrides."""\n'
        '    parser = argparse.ArgumentParser(prog="platform-server")\n'
        '    parser.add_argument("--max-pool-idle-ms", type=int, default=30000, help="Idle reaper CLI flag.")\n'
        '    parser.add_argument("--jwt-leeway-seconds", type=int, default=30, help="Startup grace option.")\n'
        '    parser.add_argument("--webhook-hmac-window-sec", type=int, default=300, help="Replay window flag.")\n'
        "    return parser\n",
        encoding="utf-8",
    )


def _write_markdown_files(root: Path) -> None:
    arch = root / "docs/architecture.md"
    arch.parent.mkdir(parents=True, exist_ok=True)
    arch.write_text(
        "# Platform Architecture\n"
        "\n"
        "## API Gateway and Routing\n"
        "\n"
        "### Ingress Proxy Topology\n"
        "\n"
        "Edge traffic enters through the Envoy ingress proxy and traverses a zero-trust mTLS\n"
        "service mesh across upstream and downstream microservices with deterministic routing.\n"
        "\n"
        "```bash\n"
        "# Fake bash heading comment inside fence must not alter section metadata\n"
        "envoy --config-path /etc/envoy/mesh.yaml \\\n"
        "    --drain-time-s 45\n"
        "```\n"
        "\n"
        "## Caching Layer\n"
        "\n"
        "### Redis Write-Through Strategy\n"
        "\n"
        "Profile reads use Redis write-through caching with TTL expiration and key invalidation.\n"
        "\n"
        "```python\n"
        "# Fake python heading comment inside fence must not break breadcrumbs\n"
        "async def update_cached_profile(redis_client, user_id: str, payload: dict) -> None:\n"
        '    key = f"profile:{user_id}"\n'
        "    # Preserve 4-space indentation for memoized TTL writes\n"
        "    await redis_client.set(key, payload, ex=600)\n"
        "```\n"
        "\n"
        "## Database Topology\n"
        "\n"
        "### Standby Replica Failover Routing\n"
        "\n"
        "During a primary database outage, application routers coordinate connection draining\n"
        "and standby replica promotion cutover so read and write recovery finishes cleanly.\n",
        encoding="utf-8",
    )

    runbook = root / "docs/runbook.md"
    runbook.write_text(
        "# Operations Runbook\n"
        "\n"
        "## Database Failover Playbook\n"
        "\n"
        "### Stage 1 Quorum Outage Detection\n"
        "\n"
        "Confirm primary database outage signals across quorum monitors before initiating\n"
        "failover switchover. Verify standby replica lag remains under two seconds.\n"
        "\n"
        "```bash\n"
        "# Check quorum health without splitting the runbook heading\n"
        "pg_failover_ctl --cluster prod-main status\n"
        "```\n"
        "\n"
        "### Stage 2 Primary Connection Draining\n"
        "\n"
        "Place active database workers into graceful connection draining mode so in-flight\n"
        "transactions complete before primary failover isolation terminates degraded sockets.\n"
        "\n"
        "### Stage 3 Standby Replica Promotion\n"
        "\n"
        "Execute standby replica promotion to elevate the healthy secondary node into the new\n"
        "writable primary role during database failover recovery cutover.\n"
        "\n"
        "### Stage 4 Cutover Routing Verification\n"
        "\n"
        "Validate post-failover switchover routing across workers, confirming write recovery\n"
        "succeeds on the promoted primary and zero degraded standby errors persist.\n"
        "\n"
        "### Stage 5 Post-Failover Standby Rebuild\n"
        "\n"
        "Reinitialize the former primary as a streaming standby replica after failover incident\n"
        "recovery so full quorum redundancy is restored for future outages.\n"
        "\n"
        "## Canary Rollout Recovery\n"
        "\n"
        "### Step 1 Prerequisite Freeze\n"
        "\n"
        "Before halting canary traffic, snapshot the active helm revision manifest and lock\n"
        "concurrent deployments using freeze token PREREQ_HELM_SNAPSHOT_901.\n"
        "\n"
        "### Step 2 Abort Trigger\n"
        "\n"
        "When telemetry fires SVC_CANARY_ABORT_814, immediately execute helm rollback for the\n"
        "degraded canary rollout and route all ingress traffic back to the stable revision.\n"
        "\n"
        "### Step 3 Post-Rollback Verification\n"
        "\n"
        "After rollback finishes, verify p99 latency stabilizes below 120ms for five minutes\n"
        "and page the on-call incident commander with POST_ROLLBACK_CLEAR_903.\n",
        encoding="utf-8",
    )


def _write_structured_and_web_files(root: Path) -> None:
    rate_limits = root / "config/rate_limits.json"
    rate_limits.parent.mkdir(parents=True, exist_ok=True)
    rate_limits.write_text(
        json.dumps(
            {
                "service": "api-rate-limiter",
                "policy_summary": (
                    "HTTP 429 throttling quotas, token buckets, and backoff windows across API endpoints."
                ),
                "endpoints": {
                    "auth_tokens": {
                        "description": "Token endpoint throttling limits, burst capacity, and HTTP 429 retry backoff.",
                        "requests_per_minute": 300,
                        "burst_capacity_per_minute": 1200,
                        "window_seconds": 60,
                        "retry_after_header": "Retry-After",
                    },
                    "query_search": {
                        "description": "Search endpoint rate limiting quotas and concurrent stream throttling window.",
                        "requests_per_minute": 600,
                        "burst_capacity_per_second": 40,
                        "concurrent_streams": 16,
                    },
                    "admin_export": {
                        "description": "Bulk export endpoint daily quota limits and throttling bucket enforcement.",
                        "daily_quota": 50,
                        "max_payload_mb": 250,
                        "backoff_multiplier": 2.0,
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    sla_csv = root / "data/sla_tiers.csv"
    sla_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_rows = [
        _CSV_HEADER,
        "community_free_tier,99.00%,480,forum,none,Best effort availability without uptime guarantee or credits",
        "developer_starter_tier,99.50%,240,email,5% credit,Entry subscription tier with standard support response",
        "startup_launch_tier,99.65%,180,email,7% credit,Startup subscription tier with email support channel",
        "team_growth_tier,99.75%,120,email_and_chat,10% credit,Growth contract with business hours support channel",
        "scale_pro_tier,99.85%,90,chat_and_portal,12% credit,Scale SLA uptime guarantee with portal response target",
        "business_silver_tier,99.90%,60,24x5_portal,15% credit,Silver SLA uptime guarantee and priority P1 triage",
        "regional_gold_tier,99.95%,30,24x7_phone,20% credit,Gold availability tier with dedicated P1 response target",
        "regulated_healthcare_tier,99.97%,20,24x7_tam,25% credit,HIPAA contract SLA uptime guarantee and credit policy",
        "regulated_financial_tier,99.98%,15,24x7_tam,30% credit,Financial services SLA tier with expedited P1 support",
        "sovereign_federal_tier,99.99%,15,cleared_desk,35% credit,Government subscription tier with guaranteed SLA",
        "global_strategic_tier,99.992%,12,dedicated_tam,40% credit,Global availability contract with priority credits",
        "enterprise_platinum_tier,99.995%,10,dedicated_war_room,50% credit,Platinum SLA uptime guarantee and credits",
    ]
    sla_csv.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")

    faq_html = root / "docs/faq.html"
    faq_html.parent.mkdir(parents=True, exist_ok=True)
    faq_html.write_text(
        "<!DOCTYPE html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "  <title>Platform FAQ</title>\n"
        f"  <style>.hero {{ color: #ff00ff; /* {_HTML_CSS_SENTINEL} */ }}</style>\n"
        f"  <script>window.__TRACKER__ = '{_HTML_JS_SENTINEL}'; console.log('init');</script>\n"
        "</head>\n"
        "<body>\n"
        "  <h1>Platform Frequently Asked Questions</h1>\n"
        "  <h2>Billing and Workspace Onboarding</h2>\n"
        "  <p>Customer billing invoices issue on the first business day of each month. "
        "New workspaces include a fourteen day sandbox trial, seat license controls, "
        "and SAML SSO onboarding.</p>\n"
        "  <h2>Webhooks and SDK Delivery</h2>\n"
        "  <p>Every outbound webhook callback carries an HMAC signature header for payload verification. "
        "The official SDK validates signed deliveries and handles exponential retry schedules "
        "with idempotency keys.</p>\n"
        f"  <script>function noisyAnalytics() {{ return '{_HTML_JS_SENTINEL}'; }}</script>\n"
        "</body>\n"
        "</html>\n",
        encoding="utf-8",
    )

    pdf_file = root / "docs/compliance_handbook.pdf"
    pdf_file.write_bytes(_build_pdf_bytes(_PDF_PAGES))


def _write_corpus(corpus_dir: Path) -> None:
    """Create the complete realistic multi-format corpus under *corpus_dir*."""
    _write_python_files(corpus_dir)
    _write_markdown_files(corpus_dir)
    _write_structured_and_web_files(corpus_dir)


# ---------------------------------------------------------------------------
# Benchmark queries and evaluation helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """A single labeled benchmark query with expected source/section/page targets."""

    query: str
    relevant_ids: frozenset[str]
    category: Literal["conceptual", "exact_identifier", "multi_format"]
    expected_substring: str


_BENCHMARK_QUERIES: tuple[EvalQuery, ...] = (
    # Conceptual / semantic queries (6)
    EvalQuery(
        query="how are expired credentials renewed?",
        relevant_ids=frozenset({"src/auth/token_service.py"}),
        category="conceptual",
        expected_substring="refresh_access_token",
    ),
    EvalQuery(
        query="database connection pooling strategy and idle cleanup",
        relevant_ids=frozenset({"src/db/pool.py"}),
        category="conceptual",
        expected_substring="AsyncConnectionPool",
    ),
    EvalQuery(
        query="audit retention period in compliance policy",
        relevant_ids=frozenset({"docs/compliance_handbook.pdf#page=2"}),
        category="conceptual",
        expected_substring="seven years",
    ),
    EvalQuery(
        query="breach disclosure timeline and cryptographic key custody",
        relevant_ids=frozenset({"docs/compliance_handbook.pdf#page=3"}),
        category="conceptual",
        expected_substring="72 hours",
    ),
    EvalQuery(
        query="data classification tiers and governance controller scope",
        relevant_ids=frozenset({"docs/compliance_handbook.pdf#page=1"}),
        category="conceptual",
        expected_substring="SOC2",
    ),
    EvalQuery(
        query="how does ingress proxy routing work across microservices",
        relevant_ids=frozenset(
            {"docs/architecture.md#Platform Architecture > API Gateway and Routing > Ingress Proxy Topology"}
        ),
        category="conceptual",
        expected_substring="Envoy ingress proxy",
    ),
    # Exact identifier / error code / CLI flag / config key queries (6)
    EvalQuery(
        query="ERR_TOKEN_SKEW_409",
        relevant_ids=frozenset({"src/auth/token_service.py"}),
        category="exact_identifier",
        expected_substring="ERR_TOKEN_SKEW_409",
    ),
    EvalQuery(
        query="--max-pool-idle-ms",
        relevant_ids=frozenset({"src/cli/flags.py"}),
        category="exact_identifier",
        expected_substring="--max-pool-idle-ms",
    ),
    EvalQuery(
        query="burst_capacity_per_minute",
        relevant_ids=frozenset({"config/rate_limits.json"}),
        category="exact_identifier",
        expected_substring="burst_capacity_per_minute",
    ),
    EvalQuery(
        query="enterprise_platinum_tier",
        relevant_ids=frozenset({"data/sla_tiers.csv"}),
        category="exact_identifier",
        expected_substring="enterprise_platinum_tier",
    ),
    EvalQuery(
        query="ERR_POOL_EXHAUSTED_503",
        relevant_ids=frozenset({"src/db/pool.py"}),
        category="exact_identifier",
        expected_substring="ERR_POOL_EXHAUSTED_503",
    ),
    EvalQuery(
        query="SVC_CANARY_ABORT_814",
        relevant_ids=frozenset({"docs/runbook.md#Operations Runbook > Canary Rollout Recovery > Step 2 Abort Trigger"}),
        category="exact_identifier",
        expected_substring="SVC_CANARY_ABORT_814",
    ),
    # Multi-format targeted queries (6)
    EvalQuery(
        query="Redis write-through caching invalidation and TTL",
        relevant_ids=frozenset(
            {"docs/architecture.md#Platform Architecture > Caching Layer > Redis Write-Through Strategy"}
        ),
        category="multi_format",
        expected_substring="update_cached_profile",
    ),
    EvalQuery(
        query="argparse CLI startup flags parser for server runtime overrides",
        relevant_ids=frozenset({"src/cli/flags.py"}),
        category="multi_format",
        expected_substring="build_argument_parser",
    ),
    EvalQuery(
        query="API endpoint throttling quotas and HTTP 429 backoff",
        relevant_ids=frozenset({"config/rate_limits.json"}),
        category="multi_format",
        expected_substring="requests_per_minute",
    ),
    EvalQuery(
        query="uptime guarantee credit policy and P1 support tiers",
        relevant_ids=frozenset({"data/sla_tiers.csv"}),
        category="multi_format",
        expected_substring="uptime_guarantee",
    ),
    EvalQuery(
        query="billing invoice schedule SAML SSO workspace onboarding",
        relevant_ids=frozenset(
            {"docs/faq.html#Platform Frequently Asked Questions > Billing and Workspace Onboarding"}
        ),
        category="multi_format",
        expected_substring="SAML SSO onboarding",
    ),
    EvalQuery(
        query="webhook HMAC signature verification and SDK retry delivery",
        relevant_ids=frozenset({"docs/faq.html#Platform Frequently Asked Questions > Webhooks and SDK Delivery"}),
        category="multi_format",
        expected_substring="HMAC signature",
    ),
)


@dataclass(frozen=True, slots=True)
class _EvalEnv:
    manager: RAGManager
    embedder: _SyntheticOllamaClient
    corpus_dir: Path
    ingestion_doc_inputs: tuple[str, ...]


def _hit_eval_id(hit: dict[str, Any], corpus_dir: Path) -> str:
    """Build a normalized evaluation identifier capturing file, PDF page, or heading section."""
    rel = Path(hit["source"]).relative_to(corpus_dir).as_posix()
    if "page" in hit:
        return f"{rel}#page={hit['page']}"
    if "section" in hit:
        return f"{rel}#{hit['section']}"
    return rel


async def _evaluate_queries(
    env: _EvalEnv,
    queries: Sequence[EvalQuery],
    *,
    top_k: int,
    retrieval_mode: Literal["hybrid", "dense", "lexical"],
) -> tuple[float, float, float, list[tuple[EvalQuery, list[dict[str, Any]]]]]:
    """Run *queries* against real QdrantLocal and return mean (Recall@k, MRR@k, NDCG@k) + hits."""
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    detailed: list[tuple[EvalQuery, list[dict[str, Any]]]] = []

    for item in queries:
        hits = await env.manager.search(item.query, top_k=top_k, retrieval_mode=retrieval_mode)
        retrieved_ids = [_hit_eval_id(hit, env.corpus_dir) for hit in hits]
        recalls.append(recall_at_k(retrieved_ids, item.relevant_ids, top_k))
        mrrs.append(mrr_at_k(retrieved_ids, item.relevant_ids, top_k))
        ndcgs.append(ndcg_at_k(retrieved_ids, item.relevant_ids, top_k))
        detailed.append((item, hits))

    count = len(queries)
    return (sum(recalls) / count, sum(mrrs) / count, sum(ndcgs) / count, detailed)


@pytest.fixture(scope="module")
def eval_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_EvalEnv]:
    """Index the multi-format corpus once into a real local Qdrant database for all eval tests."""
    root = tmp_path_factory.mktemp("rag_eval")
    corpus_dir = (root / "corpus").resolve()
    rag_dir = (root / "rag_db").resolve()
    corpus_dir.mkdir()
    _write_corpus(corpus_dir)

    settings = RAGSettings(
        rag_dir=str(rag_dir),
        embedder_model=_EMBEDDER_MODEL,
        embedding_dims=_EMBEDDING_DIMS,
        chunk_size=500,
        chunk_overlap=60,
        retrieval_mode="hybrid",
        max_chunks_per_source=2,
        neighbor_window=0,
    )
    manager = RAGManager(settings)
    embedder = _SyntheticOllamaClient()
    manager._embedding_spec = ResolvedEmbeddingSpec(
        effective_dims=_EMBEDDING_DIMS,
        native_dims=_EMBEDDING_DIMS,
        request_dimensions=None,
    )
    manager._ollama_client = cast(ollama.AsyncClient, embedder)

    async def _setup() -> dict[str, Any]:
        await manager.acreate_database("eval_corpus")
        await manager.aload_database("eval_corpus")
        return await manager.add_directory(str(corpus_dir))

    ingest_summary = asyncio.run(_setup())
    assert ingest_summary == {
        "added": 9,
        "unchanged": 0,
        "failed": 0,
        "skipped": 0,
        "pruned": 0,
        "truncated": False,
    }
    ingestion_doc_inputs = tuple(embedder.document_inputs)
    try:
        yield _EvalEnv(
            manager=manager,
            embedder=embedder,
            corpus_dir=corpus_dir,
            ingestion_doc_inputs=ingestion_doc_inputs,
        )
    finally:
        asyncio.run(manager.aclose())


# ---------------------------------------------------------------------------
# Unit tests for deterministic IR metric helpers
# ---------------------------------------------------------------------------


class TestIRMetrics:
    """Sanity checks for Recall@k, MRR@k, and NDCG@k metric implementations."""

    def test_recall_at_k(self) -> None:
        assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=3) == pytest.approx(1.0)
        assert recall_at_k(["a", "a", "b"], {"a", "c"}, k=3) == pytest.approx(0.5)
        assert recall_at_k(["b", "c", "a"], {"a"}, k=2) == pytest.approx(0.0)
        assert recall_at_k(["a"], set(), k=3) == pytest.approx(0.0)
        assert recall_at_k(["a"], {"a"}, k=0) == pytest.approx(0.0)

    def test_mrr_at_k(self) -> None:
        assert mrr_at_k(["a", "b", "c"], {"a"}, k=3) == pytest.approx(1.0)
        assert mrr_at_k(["x", "a", "b"], {"a", "b"}, k=3) == pytest.approx(0.5)
        assert mrr_at_k(["x", "y", "a"], {"a"}, k=2) == pytest.approx(0.0)
        assert mrr_at_k(["x", "y", "a"], {"a"}, k=3) == pytest.approx(1.0 / 3.0)

    def test_ndcg_at_k(self) -> None:
        assert ndcg_at_k(["a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)
        # Duplicate relevant chunks must not push NDCG above 1.0.
        assert ndcg_at_k(["a", "a", "b"], {"a"}, k=3) == pytest.approx(1.0)
        expected = (1.0 / math.log2(2) + 1.0 / math.log2(4)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
        assert ndcg_at_k(["a", "x", "b"], {"a", "b"}, k=3) == pytest.approx(expected)
        assert ndcg_at_k(["x", "y"], {"a"}, k=2) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# End-to-end RAG quality & regression gates on real QdrantLocal
# ---------------------------------------------------------------------------


def test_pdf_fixture_extracts_exact_text_per_page(eval_env: _EvalEnv) -> None:
    """Verify the generated 3-page compliance PDF extracts exact text per page via PdfReader."""
    pdf_path = eval_env.corpus_dir / "docs/compliance_handbook.pdf"
    reader = PdfReader(pdf_path)
    assert len(reader.pages) == 3
    for page_idx, expected_lines in enumerate(_PDF_PAGES):
        extracted = reader.pages[page_idx].extract_text()
        assert extracted == "\n".join(expected_lines)


def test_hybrid_retrieval_quality_gates(eval_env: _EvalEnv) -> None:
    """Full 18-query benchmark must meet Recall@5 >= 0.90, MRR@5 >= 0.80, and NDCG@5 >= 0.80."""
    mean_recall, mean_mrr, mean_ndcg, detailed = asyncio.run(
        _evaluate_queries(eval_env, _BENCHMARK_QUERIES, top_k=5, retrieval_mode="hybrid")
    )

    assert mean_recall >= 0.90, f"Hybrid Recall@5 regressed: {mean_recall:.3f}"
    assert mean_mrr >= 0.80, f"Hybrid MRR@5 regressed: {mean_mrr:.3f}"
    assert mean_ndcg >= 0.80, f"Hybrid NDCG@5 regressed: {mean_ndcg:.3f}"

    for item, hits in detailed:
        matching_hits = [hit for hit in hits if _hit_eval_id(hit, eval_env.corpus_dir) in item.relevant_ids]
        assert matching_hits, f"Missing relevant hit for query: {item.query!r}"
        assert any(item.expected_substring in hit["content"] for hit in matching_hits), (
            f"Expected content {item.expected_substring!r} missing for query {item.query!r}"
        )


def test_hybrid_beats_dense_on_exact_identifiers(eval_env: _EvalEnv) -> None:
    """Hybrid BM25+RRF must strictly outperform dense-only on Recall@3 and MRR@3 for exact tokens."""
    exact_queries = [q for q in _BENCHMARK_QUERIES if q.category == "exact_identifier"]
    assert len(exact_queries) == 6

    hybrid_recall, hybrid_mrr, _hybrid_ndcg, _ = asyncio.run(
        _evaluate_queries(eval_env, exact_queries, top_k=3, retrieval_mode="hybrid")
    )
    dense_recall, dense_mrr, _dense_ndcg, _ = asyncio.run(
        _evaluate_queries(eval_env, exact_queries, top_k=3, retrieval_mode="dense")
    )

    assert hybrid_recall > dense_recall, f"Expected hybrid Recall@3 ({hybrid_recall:.3f}) > dense ({dense_recall:.3f})"
    assert hybrid_mrr > dense_mrr, f"Expected hybrid MRR@3 ({hybrid_mrr:.3f}) > dense ({dense_mrr:.3f})"
    assert hybrid_recall >= 0.90
    assert hybrid_mrr >= 0.80


def test_metadata_fidelity_pdf_markdown_python_html_and_csv(eval_env: _EvalEnv) -> None:
    """Verify page numbers, section breadcrumbs, code indentation, line spans, HTML cleanup, and CSV headers."""
    manager = eval_env.manager

    async def _run() -> dict[str, list[dict[str, Any]]]:
        return {
            "pdf_p2": await manager.search("audit retention period in compliance policy", top_k=3),
            "pdf_p3": await manager.search("breach disclosure timeline and cryptographic key custody", top_k=3),
            "md_cache": await manager.search("Redis write-through caching invalidation and TTL", top_k=3),
            "md_gateway": await manager.search("how does ingress proxy routing work across microservices", top_k=3),
            "py_auth": await manager.search("ERR_TOKEN_SKEW_409", top_k=3),
            "py_flags": await manager.search("--max-pool-idle-ms", top_k=3),
            "html_faq": await manager.search("billing invoice schedule SAML SSO workspace onboarding", top_k=3),
            "csv_platinum": await manager.search("enterprise_platinum_tier", top_k=3),
        }

    results = asyncio.run(_run())

    # PDF metadata: exact 1-based page numbers
    pdf_p2_hit = next(h for h in results["pdf_p2"] if h["filename"] == "compliance_handbook.pdf")
    assert pdf_p2_hit["ext"] == ".pdf"
    assert pdf_p2_hit["page"] == 2
    assert "seven years" in pdf_p2_hit["content"]

    pdf_p3_hit = next(h for h in results["pdf_p3"] if h["filename"] == "compliance_handbook.pdf")
    assert pdf_p3_hit["ext"] == ".pdf"
    assert pdf_p3_hit["page"] == 3
    assert "72 hours" in pdf_p3_hit["content"]

    # Markdown metadata: nested section breadcrumbs, no fence-comment pollution, preserved indentation
    md_cache_hit = next(h for h in results["md_cache"] if h["filename"] == "architecture.md")
    assert md_cache_hit["section"] == "Platform Architecture > Caching Layer > Redis Write-Through Strategy"
    assert "Fake python heading" not in md_cache_hit["section"]
    assert '    key = f"profile:{user_id}"' in md_cache_hit["content"]
    assert "    await redis_client.set(key, payload, ex=600)" in md_cache_hit["content"]

    md_gw_hit = next(h for h in results["md_gateway"] if h["filename"] == "architecture.md")
    assert md_gw_hit["section"] == "Platform Architecture > API Gateway and Routing > Ingress Proxy Topology"
    assert "Fake bash heading" not in md_gw_hit["section"]
    assert "    --drain-time-s 45" in md_gw_hit["content"]

    # Python metadata: accurate 1-based start_line and end_line matching source file lines
    for key, rel_path in (("py_auth", "src/auth/token_service.py"), ("py_flags", "src/cli/flags.py")):
        py_hit = next(h for h in results[key] if h["source"].endswith(rel_path))
        start_line = py_hit["start_line"]
        end_line = py_hit["end_line"]
        assert isinstance(start_line, int)
        assert isinstance(end_line, int)
        assert 1 <= start_line <= end_line
        source_lines = (eval_env.corpus_dir / rel_path).read_text(encoding="utf-8").splitlines()
        excerpt = "\n".join(source_lines[start_line - 1 : end_line])
        assert py_hit["content"].strip() in excerpt

    # HTML metadata: script/style noise stripped across ALL indexed chunks and search hits
    html_hit = next(h for h in results["html_faq"] if h["filename"] == "faq.html")
    assert html_hit["section"] == "Platform Frequently Asked Questions > Billing and Workspace Onboarding"
    assert _HTML_CSS_SENTINEL not in html_hit["content"]
    assert _HTML_JS_SENTINEL not in html_hit["content"]

    client = manager._ensure_loaded()
    all_records = manager._scroll_points(client, with_payload=["filename", "content", "chunk_index"])
    html_records = [r for r in all_records if isinstance(r.payload, dict) and r.payload["filename"] == "faq.html"]
    assert len(html_records) >= 2
    for rec in html_records:
        assert isinstance(rec.payload, dict)
        assert _HTML_CSS_SENTINEL not in rec.payload["content"]
        assert _HTML_JS_SENTINEL not in rec.payload["content"]

    # CSV metadata: spans multiple chunks and repeats column headers on every chunk including chunk_index > 0
    csv_records = [r for r in all_records if isinstance(r.payload, dict) and r.payload["filename"] == "sla_tiers.csv"]
    assert len(csv_records) >= 3
    for rec in csv_records:
        assert isinstance(rec.payload, dict)
        assert rec.payload["content"].splitlines()[0] == _CSV_HEADER

    csv_hit = next(h for h in results["csv_platinum"] if h["filename"] == "sla_tiers.csv")
    assert csv_hit["chunk_index"] >= 1
    assert csv_hit["content"].splitlines()[0] == _CSV_HEADER
    assert "enterprise_platinum_tier" in csv_hit["content"]


def test_source_diversity_cap_max_chunks_per_source(eval_env: _EvalEnv) -> None:
    """Querying a multi-chunk failover topic caps hits per source while surfacing diverse files."""
    manager = eval_env.manager
    cap = manager.settings.max_chunks_per_source
    assert cap == 2

    # Confirm docs/runbook.md actually has far more matching chunks than max_chunks_per_source.
    client = manager._ensure_loaded()
    records = manager._scroll_points(client, with_payload=["filename", "content"])
    runbook_failover_chunks = [
        r
        for r in records
        if isinstance(r.payload, dict)
        and r.payload["filename"] == "runbook.md"
        and "failover" in r.payload["content"].lower()
    ]
    assert len(runbook_failover_chunks) >= 5

    hits = asyncio.run(
        manager.search(
            "database failover standby replica promotion and connection draining recovery",
            top_k=6,
            retrieval_mode="hybrid",
        )
    )
    counts = Counter(hit["filename"] for hit in hits)
    assert max(counts.values()) <= cap
    assert counts["runbook.md"] == cap
    assert len(counts) >= 3
    assert {"runbook.md", "pool.py", "architecture.md"}.issubset(counts.keys())


def test_neighbor_expansion_retrieves_adjacent_context(eval_env: _EvalEnv) -> None:
    """expand_neighbors=True merges chunk_index +/- 1 context absent from the matched chunk alone."""
    manager = eval_env.manager

    async def _run() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        plain = await manager.search("SVC_CANARY_ABORT_814", top_k=1, expand_neighbors=False)
        expanded = await manager.search("SVC_CANARY_ABORT_814", top_k=1, expand_neighbors=True)
        return plain, expanded

    plain_hits, expanded_hits = asyncio.run(_run())
    assert len(plain_hits) == 1
    assert len(expanded_hits) == 1

    plain = plain_hits[0]
    expanded = expanded_hits[0]

    assert "SVC_CANARY_ABORT_814" in plain["content"]
    assert "PREREQ_HELM_SNAPSHOT_901" not in plain["content"]
    assert "POST_ROLLBACK_CLEAR_903" not in plain["content"]
    assert "expanded" not in plain

    assert expanded["expanded"] is True
    pos_prev = expanded["content"].index("PREREQ_HELM_SNAPSHOT_901")
    pos_curr = expanded["content"].index("SVC_CANARY_ABORT_814")
    pos_next = expanded["content"].index("POST_ROLLBACK_CLEAR_903")
    assert pos_prev < pos_curr < pos_next
    assert expanded["start_line"] < plain["start_line"]
    assert expanded["end_line"] > plain["end_line"]


def test_asymmetric_prefixes_and_clean_qdrant_payloads(eval_env: _EvalEnv) -> None:
    """Verify EmbeddingGemma asymmetric prefixes reach the embedder while Qdrant payloads stay clean."""
    manager = eval_env.manager
    embedder = eval_env.embedder

    assert embedder.models_seen == {_EMBEDDER_MODEL}
    assert not embedder.other_inputs

    # Document ingestion formatted every chunk with `title: ... | text: ...`.
    assert len(eval_env.ingestion_doc_inputs) >= 20
    assert all(text.startswith("title: ") and _DOC_PREFIX_SEP in text for text in eval_env.ingestion_doc_inputs)
    assert any(
        text.startswith(
            "title: architecture.md (Platform Architecture > Caching Layer > Redis Write-Through Strategy) | text: "
        )
        for text in eval_env.ingestion_doc_inputs
    )
    assert any(text.startswith("title: token_service.py | text: ") for text in eval_env.ingestion_doc_inputs)

    # Query embedding formats queries with `task: search result | query: ...`.
    probe_query = "audit retention period in compliance policy"
    hits = asyncio.run(manager.search(probe_query, top_k=3, retrieval_mode="hybrid"))
    assert f"task: search result | query: {probe_query}" in embedder.query_inputs
    assert hits

    # Stored Qdrant payloads and returned hits must never contain asymmetric prefixes.
    client = manager._ensure_loaded()
    stored = manager._scroll_points(client, with_payload=["content"])
    assert len(stored) == len(eval_env.ingestion_doc_inputs)
    for rec in stored:
        assert isinstance(rec.payload, dict)
        content = rec.payload["content"]
        assert not content.startswith("title: ")
        assert _DOC_PREFIX_SEP not in content
        assert _QUERY_PREFIX_SEP not in content

    for hit in hits:
        assert not hit["content"].startswith("title: ")
        assert _DOC_PREFIX_SEP not in hit["content"]
        assert _QUERY_PREFIX_SEP not in hit["content"]
