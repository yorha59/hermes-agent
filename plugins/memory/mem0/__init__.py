"""Mem0 memory plugin — MemoryProvider interface.

Local-mode Mem0: uses Qdrant (TrueNAS), Gemini embeddings (free tier),
and Z.ai Coding Plan LLM for fact extraction. No cloud Mem0 API needed.

Config via $HERMES_HOME/mem0.json:
  qdrant_host       — Qdrant host (default: 192.168.100.150)
  qdrant_port       — Qdrant port (default: 6333)
  collection_name   — Qdrant collection (default: hermes_mem0)
  google_api_key    — Google AI API key for Gemini embeddings
  llm_model         — LLM model name (default: glm-5.1)
  llm_base_url      — LLM base URL (default: Z.ai coding plan)
  llm_api_key       — LLM API key
  user_id           — User identifier (default: hermes-user)
  agent_id          — Agent identifier (default: hermes)
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider, spawn_context_thread
from tools.registry import tool_error

logger = logging.getLogger(__name__)

# Circuit breaker: after this many consecutive failures, pause API calls
# for _BREAKER_COOLDOWN_SECS to avoid hammering a down server.
_BREAKER_THRESHOLD = 5
_BREAKER_COOLDOWN_SECS = 120


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _load_config() -> dict:
    """Load config from mem0.json with env var fallbacks."""
    from hermes_constants import get_hermes_home

    config = {
        "qdrant_host": os.environ.get("MEM0_QDRANT_HOST", "192.168.100.150"),
        "qdrant_port": int(os.environ.get("MEM0_QDRANT_PORT", "6333")),
        "collection_name": os.environ.get("MEM0_COLLECTION", "hermes_mem0"),
        "google_api_key": os.environ.get("GOOGLE_API_KEY", ""),
        "llm_model": os.environ.get("MEM0_LLM_MODEL", "glm-5.1"),
        "llm_base_url": os.environ.get("MEM0_LLM_BASE_URL", "https://api.z.ai/api/coding/paas/v4/"),
        "llm_api_key": os.environ.get("MEM0_LLM_API_KEY", ""),
        "user_id": os.environ.get("MEM0_USER_ID", "hermes-user"),
        "agent_id": os.environ.get("MEM0_AGENT_ID", "hermes"),
    }

    config_path = get_hermes_home() / "mem0.json"
    if config_path.exists():
        try:
            file_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            config.update({k: v for k, v in file_cfg.items()
                          if v is not None and v != ""})
        except Exception:
            pass

    # Auto-detect Z.ai key from Hermes .env if llm_api_key not set
    if not config.get("llm_api_key"):
        zai_key = os.environ.get("ZAI_API_KEY", "")
        if zai_key:
            config["llm_api_key"] = zai_key

    return config


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

PROFILE_SCHEMA = {
    "name": "mem0_profile",
    "description": (
        "Retrieve all stored memories about the user — preferences, facts, "
        "project context. Fast, no reranking. Use at conversation start."
    ),
    "parameters": {"type": "object", "properties": {}, "required": []},
}

SEARCH_SCHEMA = {
    "name": "mem0_search",
    "description": (
        "Search memories by meaning. Returns relevant facts ranked by similarity. "
        "Set rerank=true for higher accuracy on important queries."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "rerank": {"type": "boolean", "description": "Enable reranking for precision (default: false)."},
            "top_k": {"type": "integer", "description": "Max results (default: 10, max: 50)."},
        },
        "required": ["query"],
    },
}

CONCLUDE_SCHEMA = {
    "name": "mem0_conclude",
    "description": (
        "Store a durable fact about the user. Stored verbatim (no LLM extraction). "
        "Use for explicit preferences, corrections, or decisions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "conclusion": {"type": "string", "description": "The fact to store."},
        },
        "required": ["conclusion"],
    },
}


# ---------------------------------------------------------------------------
# MemoryProvider implementation
# ---------------------------------------------------------------------------

class Mem0MemoryProvider(MemoryProvider):
    """Local Mem0 with Qdrant + Gemini embeddings + Z.ai LLM."""

    def __init__(self):
        self._config = None
        self._client = None
        self._client_lock = threading.Lock()
        self._user_id = "hermes-user"
        self._agent_id = "hermes"
        self._prefetch_result = ""
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread = None
        self._sync_thread = None
        # Circuit breaker state
        self._consecutive_failures = 0
        self._breaker_open_until = 0.0

    @property
    def name(self) -> str:
        return "mem0"

    def is_available(self) -> bool:
        if importlib.util.find_spec("mem0") is None:
            return False
        cfg = _load_config()
        return bool(cfg.get("google_api_key") or os.environ.get("GOOGLE_API_KEY"))

    def unavailable_reason(self) -> str:
        if importlib.util.find_spec("mem0") is None:
            return "mem0ai is not installed — run: pip install mem0ai"
        if not (_load_config().get("google_api_key") or os.environ.get("GOOGLE_API_KEY")):
            return "Google AI API key for Gemini embeddings is not configured (google_api_key / GOOGLE_API_KEY)"
        return ""

    def save_config(self, values, hermes_home):
        """Write config to $HERMES_HOME/mem0.json."""
        from pathlib import Path
        config_path = Path(hermes_home) / "mem0.json"
        existing = {}
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text())
            except Exception:
                pass
        existing.update(values)
        config_path.write_text(json.dumps(existing, indent=2))

    def get_config_schema(self):
        return [
            {"key": "google_api_key", "description": "Google AI API key for Gemini embeddings (free tier)", "secret": True, "required": True, "env_var": "GOOGLE_API_KEY", "url": "https://aistudio.google.com/apikey"},
            {"key": "qdrant_host", "description": "Qdrant host", "default": "192.168.100.150"},
            {"key": "qdrant_port", "description": "Qdrant port", "default": "6333"},
            {"key": "collection_name", "description": "Qdrant collection name", "default": "hermes_mem0"},
            {"key": "user_id", "description": "User identifier", "default": "hermes-user"},
            {"key": "agent_id", "description": "Agent identifier", "default": "hermes"},
        ]

    def _get_client(self):
        """Thread-safe client accessor with lazy initialization."""
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                from mem0 import Memory

                google_key = self._config.get("google_api_key", "")
                if not google_key:
                    google_key = os.environ.get("GOOGLE_API_KEY", "")

                self._client = Memory.from_config({
                    "vector_store": {
                        "provider": "qdrant",
                        "config": {
                            "host": self._config.get("qdrant_host", "192.168.100.150"),
                            "port": self._config.get("qdrant_port", 6333),
                            "collection_name": self._config.get("collection_name", "hermes_mem0"),
                            "embedding_model_dims": 3072,
                        }
                    },
                    "embedder": {
                        "provider": "gemini",
                        "config": {
                            "model": "models/gemini-embedding-001",
                            "embedding_dims": 3072,
                            "api_key": google_key,
                        }
                    },
                    "llm": {
                        "provider": "openai",
                        "config": {
                            "model": self._config.get("llm_model", "glm-5.1"),
                            "openai_base_url": self._config.get("llm_base_url", "https://api.z.ai/api/coding/paas/v4/"),
                            "api_key": self._config.get("llm_api_key", ""),
                        }
                    },
                })
                logger.info("Mem0 local client initialized (Qdrant=%s:%s/%s)",
                           self._config.get("qdrant_host"), self._config.get("qdrant_port"),
                           self._config.get("collection_name"))
                return self._client
            except ImportError as e:
                import traceback
                raise RuntimeError(
                    f"mem0 import failed: {e!r}\n"
                    f"sys.path[:4]={sys.path[:4]}\n"
                    f"tb: {traceback.format_exc()[-800:]}"
                )

    def _is_breaker_open(self) -> bool:
        """Return True if the circuit breaker is tripped (too many failures)."""
        if self._consecutive_failures < _BREAKER_THRESHOLD:
            return False
        if time.monotonic() >= self._breaker_open_until:
            self._consecutive_failures = 0
            return False
        return True

    def _record_success(self):
        self._consecutive_failures = 0

    def _record_failure(self):
        self._consecutive_failures += 1
        if self._consecutive_failures >= _BREAKER_THRESHOLD:
            self._breaker_open_until = time.monotonic() + _BREAKER_COOLDOWN_SECS
            logger.warning(
                "Mem0 circuit breaker tripped after %d consecutive failures. "
                "Pausing API calls for %ds.",
                self._consecutive_failures, _BREAKER_COOLDOWN_SECS,
            )

    def initialize(self, session_id: str, **kwargs) -> None:
        self._config = _load_config()
        # Prefer gateway-provided user_id for per-user memory scoping;
        # fall back to config/env default for CLI (single-user) sessions.
        self._user_id = kwargs.get("user_id") or self._config.get("user_id", "hermes-user")
        self._agent_id = self._config.get("agent_id", "hermes")

    def _read_filters(self) -> Dict[str, Any]:
        """Filters for search/get_all — scoped to user only for cross-session recall."""
        return {"user_id": self._user_id}

    def _write_filters(self) -> Dict[str, Any]:
        """Filters for add — scoped to user + agent for attribution."""
        return {"user_id": self._user_id, "agent_id": self._agent_id}

    @staticmethod
    def _unwrap_results(response: Any) -> list:
        """Normalize Mem0 API response — v2 wraps results in {"results": [...]}."""
        if isinstance(response, dict):
            return response.get("results", [])
        if isinstance(response, list):
            return response
        return []

    def system_prompt_block(self) -> str:
        return (
            "# Mem0 Memory\n"
            f"Active (local Qdrant). User: {self._user_id}.\n"
            "Use mem0_search to find memories, mem0_conclude to store facts, "
            "mem0_profile for a full overview."
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            # 0.5s best-effort wait: rapid-fire turns must not block 3s on a
            # background search; if it's not done we simply skip injection.
            self._prefetch_thread.join(timeout=0.5)
        with self._prefetch_lock:
            result = self._prefetch_result
            self._prefetch_result = ""
        if not result:
            return ""
        return f"## Mem0 Memory\n{result}"

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if self._is_breaker_open():
            return

        def _run():
            try:
                client = self._get_client()
                results = self._unwrap_results(client.search(
                    query=query,
                    filters=self._read_filters(),
                    top_k=5,
                ))
                if results:
                    lines = [r.get("memory", "") for r in results if r.get("memory")]
                    with self._prefetch_lock:
                        self._prefetch_result = "\n".join(f"- {l}" for l in lines)
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.debug("Mem0 prefetch failed: %s", e)

        self._prefetch_thread = spawn_context_thread(target=_run, name="mem0-prefetch", daemon=True)
        self._prefetch_thread.start()

    def sync_turn(
        self, user_content: str, assistant_content: str, *, session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None, turn_author: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Send the turn to Mem0 for server-side fact extraction (non-blocking)."""
        if self._is_breaker_open():
            return

        def _sync():
            try:
                client = self._get_client()
                messages = [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ]
                client.add(messages, **self._write_filters())
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.warning("Mem0 sync failed: %s", e)

        # Don't block the turn-end path on a slow previous sync (add() takes
        # ~5s: GLM extraction + Gemini embedding); best-effort 0.5s wait,
        # then let the new sync run concurrently (HTTP clients are thread-safe).
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=0.5)

        self._sync_thread = spawn_context_thread(target=_sync, name="mem0-sync", daemon=True)
        self._sync_thread.start()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [PROFILE_SCHEMA, SEARCH_SCHEMA, CONCLUDE_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if self._is_breaker_open():
            return json.dumps({
                "error": "Mem0 API temporarily unavailable (multiple consecutive failures). Will retry automatically."
            })

        try:
            client = self._get_client()
        except Exception as e:
            return tool_error(str(e))

        if tool_name == "mem0_profile":
            try:
                memories = self._unwrap_results(client.get_all(filters=self._read_filters()))
                self._record_success()
                if not memories:
                    return json.dumps({"result": "No memories stored yet."})
                lines = [m.get("memory", "") for m in memories if m.get("memory")]
                return json.dumps({"result": "\n".join(lines), "count": len(lines)})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Failed to fetch profile: {e}")

        elif tool_name == "mem0_search":
            query = args.get("query", "")
            if not query:
                return tool_error("Missing required parameter: query")
            top_k = min(int(args.get("top_k", 10)), 50)
            try:
                results = self._unwrap_results(client.search(
                    query=query,
                    filters=self._read_filters(),
                    top_k=top_k,
                ))
                self._record_success()
                if not results:
                    return json.dumps({"result": "No relevant memories found."})
                items = [{"memory": r.get("memory", ""), "score": r.get("score", 0)} for r in results]
                return json.dumps({"results": items, "count": len(items)})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Search failed: {e}")

        elif tool_name == "mem0_conclude":
            conclusion = args.get("conclusion", "")
            if not conclusion:
                return tool_error("Missing required parameter: conclusion")
            try:
                client.add(
                    [{"role": "user", "content": conclusion}],
                    **self._write_filters(),
                    infer=False,
                )
                self._record_success()
                return json.dumps({"result": "Fact stored."})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Failed to store: {e}")

        return tool_error(f"Unknown tool: {tool_name}")

    def shutdown(self) -> None:
        for t in (self._prefetch_thread, self._sync_thread):
            if t and t.is_alive():
                t.join(timeout=5.0)
        with self._client_lock:
            self._client = None


def register(ctx) -> None:
    """Register Mem0 as a memory provider plugin."""
    ctx.register_memory_provider(Mem0MemoryProvider())
