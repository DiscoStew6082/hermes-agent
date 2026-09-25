"""Backend abstraction for Mem0 Platform and OSS modes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager, suppress
import threading
from typing import Any


_MEM0_CONSTRUCTION_LOCK = threading.RLock()


@contextmanager
def _local_mem0_environment():
    """Keep Mem0 offline during import/construction without leaking profile settings."""
    import os
    import sys

    keys = ("MEM0_TELEMETRY", "FASTEMBED_CACHE_PATH", "HF_HUB_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE")
    saved = {key: os.environ.get(key) for key in keys}
    os.environ["MEM0_TELEMETRY"] = "False"
    for name in ("mem0.memory.telemetry", "mem0.memory.main"):
        module = sys.modules.get(name)
        if module is not None:
            module.MEM0_TELEMETRY = False
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _add_kwargs(user_id: str, agent_id: str, infer: bool, metadata: dict | None) -> dict[str, Any]:
    return {"user_id": user_id, "agent_id": agent_id, "infer": infer, **({"metadata": metadata} if metadata else {})}


def _unwrap_results(response: Any) -> list:
    """Normalize API response — extract results list from dict or pass through."""
    return response.get("results", []) if isinstance(response, dict) else response if isinstance(response, list) else []


class Mem0Backend(ABC):
    """Unified interface over Platform (MemoryClient), self-hosted (HTTP) and OSS (Memory) backends.
    update()/delete() are template methods: subclasses implement raw ``_update``/``_delete``."""

    @abstractmethod
    def search(self, query: str, *, filters: dict, top_k: int = 10, rerank: bool = False) -> list[dict]: ...
    @abstractmethod
    def add(self, messages: list, *, user_id: str, agent_id: str, infer: bool = False, metadata: dict | None = None) -> dict: ...
    @abstractmethod
    def _update(self, memory_id: str, text: str) -> None: ...
    @abstractmethod
    def _delete(self, memory_id: str) -> None: ...

    def update(self, memory_id: str, text: str) -> dict:
        self._update(memory_id, text)
        return {"result": "Memory updated.", "memory_id": memory_id}

    def delete(self, memory_id: str) -> dict:
        self._delete(memory_id)
        return {"result": "Memory deleted.", "memory_id": memory_id}

    def close(self) -> None:
        pass


class PlatformBackend(Mem0Backend):
    """Wraps mem0.MemoryClient for Mem0 Platform (cloud API)."""

    def __init__(self, api_key: str):
        from mem0 import MemoryClient
        self._client = MemoryClient(api_key=api_key)

    def search(self, query: str, *, filters: dict, top_k: int = 10, rerank: bool = False) -> list[dict]:
        return _unwrap_results(self._client.search(query, filters=filters, top_k=top_k, rerank=rerank))

    def add(self, messages: list, *, user_id: str, agent_id: str, infer: bool = False, metadata: dict | None = None) -> dict:
        return self._client.add(messages, **_add_kwargs(user_id, agent_id, infer, metadata))

    def _update(self, memory_id: str, text: str) -> None:
        self._client.update(memory_id=memory_id, text=text)

    def _delete(self, memory_id: str) -> None:
        self._client.delete(memory_id=memory_id)


class SelfHostedBackend(Mem0Backend):
    """Direct HTTP backend for a self-hosted Mem0 server (the FastAPI ``server/``).
    mem0.MemoryClient is hardwired to the cloud API (``Authorization: Token``, ``GET /v1/ping/`` in ``__init__``),
    so this speaks the server's real contract: ``X-API-Key`` auth and the ``/memories`` / ``/search`` routes."""

    def __init__(self, api_key: str, host: str, transport=None):
        import httpx
        headers = {"Content-Type": "application/json", **({"X-API-Key": api_key} if api_key else {})}  # key omitted only for AUTH_DISABLED servers
        # Connect-level retries keep one dropped SYN from counting toward the breaker. ``transport`` is injectable for tests.
        self._client = httpx.Client(base_url=host.rstrip("/"), headers=headers, timeout=30.0, transport=transport or httpx.HTTPTransport(retries=2))

    def _json(self, method: str, path: str, **kwargs) -> Any:
        resp = self._client.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def search(self, query: str, *, filters: dict, top_k: int = 10, rerank: bool = False) -> list[dict]:
        # rerank is platform-only; the self-hosted /search ignores it. user_id belongs in filters (top-level is deprecated).
        return _unwrap_results(self._json("POST", "/search", json={"query": query, "top_k": top_k, **({"filters": filters} if filters else {})}))

    def add(self, messages: list, *, user_id: str, agent_id: str, infer: bool = False, metadata: dict | None = None) -> dict:
        return self._json("POST", "/memories", json={"messages": messages, **_add_kwargs(user_id, agent_id, infer, metadata)})

    def _update(self, memory_id: str, text: str) -> None:
        self._json("PUT", f"/memories/{memory_id}", json={"text": text})

    def _delete(self, memory_id: str) -> None:
        self._json("DELETE", f"/memories/{memory_id}")

    def close(self) -> None:
        with suppress(Exception):
            self._client.close()


_DIRECT_OPENAI_PROVIDER = "hermes_openai"
_DIRECT_OPENAI_CLASS_PATH = "plugins.memory.mem0._openai_llm.DirectOpenAILLM"


def _register_direct_openai_provider() -> None:
    """Register Hermes' OpenAI-only Mem0 LLM provider once per factory."""
    from mem0.configs.llms.openai import OpenAIConfig
    from mem0.utils.factory import LlmFactory
    provider_map = getattr(LlmFactory, "provider_to_class", None)
    register_provider = getattr(LlmFactory, "register_provider", None)
    if not isinstance(provider_map, dict) or not callable(register_provider):
        raise RuntimeError("mem0 LlmFactory does not support the provider registration required for the Hermes OpenAI OSS backend")
    if provider_map.get(_DIRECT_OPENAI_PROVIDER) != (_DIRECT_OPENAI_CLASS_PATH, OpenAIConfig):
        register_provider(_DIRECT_OPENAI_PROVIDER, _DIRECT_OPENAI_CLASS_PATH, OpenAIConfig)


class OSSBackend(Mem0Backend):
    """Wraps mem0.Memory for self-hosted (OSS) mode."""

    def __init__(self, oss_config: dict):
        with _MEM0_CONSTRUCTION_LOCK, _local_mem0_environment():
            self._initialize(oss_config)

    def _initialize(self, oss_config: dict):
        import os
        hybrid_config = oss_config.get("hybrid")
        if hybrid_config:
            from ._local_hybrid import assert_local_hybrid_runtime_ready
            assert_local_hybrid_runtime_ready(dict(hybrid_config))
        from mem0 import Memory
        from ._oss_providers import EMBEDDER_PROVIDERS, KNOWN_DIMS, LLM_PROVIDERS

        def _provider_block(name: str, registry: dict) -> dict:
            """Copy of oss_config[name] with the legacy ``api_base`` key mapped to the provider's canonical base-URL key."""
            block = dict(oss_config[name])
            if name == "embedder" and str(block.get("provider", "")).strip().lower() == "qwen3_huggingface":
                block["provider"] = "huggingface"
            provider_config = dict(block.get("config", {}))
            legacy_base = provider_config.pop("api_base", None)
            canonical_key = registry.get(str(block.get("provider") or "").strip().lower(), {}).get("base_url_key")
            if legacy_base and canonical_key:
                provider_config.setdefault(canonical_key, legacy_base)
            block["config"] = provider_config
            return block

        vector_store = dict(oss_config["vector_store"])
        vs_config = dict(vector_store.get("config", {}))
        if vs_config.get("path"):
            vs_config["path"] = os.path.expanduser(vs_config["path"])
        embedder_config = oss_config.get("embedder", {}).get("config", {})
        dims = embedder_config.get("embedding_dims") or KNOWN_DIMS.get(embedder_config.get("model", ""))
        if dims:
            vs_config["embedding_model_dims"] = dims
            self._validate_collection_dims(vector_store.get("provider", "qdrant"), vs_config, dims)
        vector_store["config"] = vs_config
        config = {"vector_store": vector_store, "llm": _provider_block("llm", LLM_PROVIDERS), "embedder": _provider_block("embedder", EMBEDDER_PROVIDERS), "version": "v1.1"}
        history_db_path = oss_config.get("history_db_path")
        if history_db_path:
            config["history_db_path"] = os.path.expanduser(str(history_db_path))

        def construct_memory(config):
            if str(config["llm"].get("provider") or "").strip().lower() == "openai":
                # mem0 validates LlmConfig.provider before its factory lookup: build the supported OpenAI config, then swap the provider.
                _register_direct_openai_provider()
                from mem0.configs.base import MemoryConfig
                memory_config = MemoryConfig(**config)
                try:
                    memory_config.llm.provider = _DIRECT_OPENAI_PROVIDER
                except (AttributeError, TypeError) as exc:
                    raise RuntimeError("mem0 MemoryConfig does not expose a mutable llm.provider for the Hermes OpenAI OSS backend") from exc
                return Memory(memory_config)
            else:
                return Memory.from_config(config)

        if str(oss_config.get("embedder", {}).get("provider", "")).strip().lower() == "qwen3_huggingface":
            from mem0.utils.factory import EmbedderFactory
            from ._qwen3_embedder import install_qwen3_embedder_for_memory_construction
            self._memory = install_qwen3_embedder_for_memory_construction(
                config, memory_constructor=construct_memory, embedder_factory=EmbedderFactory,
            )
        else:
            self._memory = construct_memory(config)
        if hybrid_config:
            try:
                self._assert_local_hybrid_enabled()
            except Exception:
                self.close()
                raise

    def _assert_local_hybrid_enabled(self) -> None:
        """Initialize both encoders while their profile's offline cache is bound.

        Mem0 creates the entity store lazily during inferred adds/searches. Leaving
        its encoder cold would use the ambient cache after construction restores
        the environment and could silently omit BM25 vectors from entity rows.
        """
        for store_name in ("vector_store", "entity_store"):
            vector_store = getattr(self._memory, store_name, None)
            if vector_store is None or getattr(vector_store, "_has_bm25_slot", None) is not True:
                raise RuntimeError(f"local Mem0 hybrid mode requires a Qdrant BM25 sparse slot in {store_name}")
            get_encoder = getattr(vector_store, "_get_bm25_encoder", None)
            if not callable(get_encoder) or get_encoder() is None:
                raise RuntimeError(f"local Mem0 hybrid mode could not load its {store_name} BM25 encoder")

    @staticmethod
    def _validate_collection_dims(provider: str, vs_config: dict, expected_dims: int) -> None:
        """Fail closed when an existing vector collection has incompatible dimensions."""
        collection_name = vs_config.get("collection_name", "mem0")
        if provider == "qdrant":
            from qdrant_client import QdrantClient

            path = vs_config.get("path")
            url = vs_config.get("url")
            host = vs_config.get("host")
            port = vs_config.get("port")
            if path:
                client = QdrantClient(path=path)
            elif url:
                client = QdrantClient(url=url, api_key=vs_config.get("api_key"))
            elif host and port:
                client = QdrantClient(
                    host=host,
                    port=port,
                    api_key=vs_config.get("api_key"),
                    https=vs_config.get("https"),
                )
            else:
                return
            try:
                if not client.collection_exists(collection_name):
                    return
                info = client.get_collection(collection_name)
                vectors = info.config.params.vectors
                # Named-vector collections expose a dict; unnamed expose an object with .size.
                if isinstance(vectors, dict):
                    first = next(iter(vectors.values()), None)
                    current_dims = first.size if first else None
                else:
                    current_dims = getattr(vectors, "size", None)
                if current_dims is None:
                    raise ValueError(
                        f"existing Qdrant collection '{collection_name}' has no readable dense dimension"
                    )
                if current_dims != expected_dims:
                    raise ValueError(
                        f"existing Qdrant collection '{collection_name}' uses {current_dims} dimensions; "
                        f"configured embedder requires {expected_dims}. Choose a fresh collection name."
                    )
            finally:
                client.close()
        elif provider == "pgvector":
            import psycopg2

            conn_params = {}
            for k in ("host", "port", "user", "password", "dbname"):
                if vs_config.get(k):
                    conn_params[k] = vs_config[k]
            if vs_config.get("sslmode"):
                conn_params["sslmode"] = vs_config["sslmode"]
            conn = psycopg2.connect(**conn_params)
            conn.autocommit = True
            try:
                cur = conn.cursor()
                try:
                    cur.execute(
                        "SELECT atttypmod FROM pg_attribute "
                        "WHERE attrelid = %s::regclass AND attname = 'vector'",
                        (collection_name,),
                    )
                    row = cur.fetchone()
                    if row and row[0] > 0 and row[0] != expected_dims:
                        raise ValueError(
                            f"existing PGVector table '{collection_name}' uses {row[0]} dimensions; "
                            f"configured embedder requires {expected_dims}. Choose a fresh table name."
                        )
                finally:
                    cur.close()
            finally:
                conn.close()

    def search(self, query: str, *, filters: dict, top_k: int = 10, rerank: bool = False) -> list[dict]:
        return _unwrap_results(self._memory.search(query, filters=filters, top_k=top_k))

    def add(self, messages: list, *, user_id: str, agent_id: str, infer: bool = False, metadata: dict | None = None) -> dict:
        if infer:
            from ._extraction import extraction_scope
            with extraction_scope():
                return self._memory.add(messages, **_add_kwargs(user_id, agent_id, infer, metadata))
        return self._memory.add(messages, **_add_kwargs(user_id, agent_id, infer, metadata))

    def _update(self, memory_id: str, text: str) -> None:
        self._memory.update(memory_id, data=text)

    def _delete(self, memory_id: str) -> None:
        self._memory.delete(memory_id)

    def close(self):
        with suppress(Exception):
            telemetry = getattr(self._memory, "telemetry", None)
            if telemetry and hasattr(telemetry, "posthog"):
                with suppress(Exception):
                    telemetry.posthog.shutdown()
            vs = getattr(self._memory, "vector_store", None)
            # Memory, then its vector store, then the store's raw client; the first failure aborts the chain.
            for obj in filter(None, (self._memory, vs, getattr(vs, "client", None))):
                if hasattr(obj, "close"):
                    obj.close()
