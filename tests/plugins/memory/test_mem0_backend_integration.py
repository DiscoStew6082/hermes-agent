"""Integration coverage for Hermes' pinned Mem0 OSS boundary."""

import copy
import os
from types import SimpleNamespace

import pytest


pytest.importorskip("mem0", reason="requires the existing mem0 extra")


@pytest.mark.parametrize("embedder_provider", ["ollama", "qwen3_huggingface"])
def test_openai_backend_uses_real_mem0_config_and_factory(monkeypatch, tmp_path, embedder_provider):
    mem0_dir = tmp_path / "mem0"
    monkeypatch.setenv("MEM0_DIR", str(mem0_dir))
    monkeypatch.setenv("OPENAI_API_KEY", "environment-openai-sentinel")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-sentinel")

    import openai
    from mem0.memory import main as memory_main
    from mem0.utils.factory import EmbedderFactory, LlmFactory

    from plugins.memory.mem0._backend import OSSBackend
    from plugins.memory.mem0._openai_llm import DirectOpenAILLM

    clients = []
    requests = []

    class FakeOpenAI:
        def __init__(self, *, api_key, base_url):
            self.api_key = api_key
            self.base_url = base_url
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )
            clients.append(self)

        @staticmethod
        def _create(**params):
            requests.append(params)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="direct answer",
                            tool_calls=None,
                        )
                    )
                ]
            )

    class DummyVectorStore:
        pass

    class DummyDB:
        def __init__(self, _path):
            pass

    monkeypatch.setattr(
        LlmFactory,
        "provider_to_class",
        dict(LlmFactory.provider_to_class),
    )
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    original_huggingface = EmbedderFactory.provider_to_class["huggingface"]
    embeddings = []
    if embedder_provider == "qwen3_huggingface":
        from plugins.memory.mem0 import _qwen3_embedder

        class LocalQwenEncoder:
            def __init__(self, config):
                embeddings.append(config)

        monkeypatch.setattr(_qwen3_embedder, "Qwen3Embedding", LocalQwenEncoder)
    else:
        monkeypatch.setattr(
            memory_main.EmbedderFactory, "create", lambda *_args, **_kwargs: object(),
        )
    monkeypatch.setattr(
        memory_main.VectorStoreFactory,
        "create",
        lambda *_args, **_kwargs: DummyVectorStore(),
    )
    monkeypatch.setattr(memory_main, "SQLiteManager", DummyDB)
    monkeypatch.setattr(memory_main, "MEM0_TELEMETRY", False)
    monkeypatch.setattr(memory_main, "capture_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        OSSBackend,
        "_validate_collection_dims",
        staticmethod(lambda *_args, **_kwargs: None),
    )

    config = {
        "llm": {
            "provider": "openai",
            "config": {
                "model": "gpt-5-mini",
                "api_key": "configured-openai-sentinel",
                "openai_base_url": "https://openai.example/v1",
                "models": ["router-model"],
                "route": "lowest-latency",
            },
        },
        "embedder": {
            "provider": "ollama",
            "config": {
                "model": "nomic-embed-text",
                "ollama_base_url": "http://ollama.example:11434",
                "embedding_dims": 768,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "mem0",
                "path": str(tmp_path / "qdrant"),
            },
        },
    }
    if embedder_provider == "qwen3_huggingface":
        config["embedder"] = {
            "provider": embedder_provider,
            "config": {"model": str(tmp_path / "local-qwen"), "embedding_dims": 2560,
                       "model_kwargs": {"local_files_only": True}},
        }
    config["history_db_path"] = str(tmp_path / "profile-history.sqlite")
    original_config = copy.deepcopy(config)
    environment = dict(os.environ)

    backend = OSSBackend(config)
    result = backend._memory.llm.generate_response(
        [{"role": "user", "content": "remember tea"}]
    )

    assert backend._memory.config.history_db_path == config["history_db_path"]
    assert EmbedderFactory.provider_to_class["huggingface"] == original_huggingface
    if embedder_provider == "qwen3_huggingface":
        assert len(embeddings) == 1
        assert embeddings[0].embedding_dims == 2560
        assert embeddings[0].model_kwargs == {"local_files_only": True}
    assert isinstance(backend._memory.llm, DirectOpenAILLM)
    assert len(clients) == 1
    assert clients[0].api_key == "configured-openai-sentinel"
    assert clients[0].base_url == "https://openai.example/v1"
    assert requests == [
        {
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "remember tea"}],
        }
    ]
    assert result == "direct answer"
    assert config == original_config
    assert dict(os.environ) == environment


def test_inferred_memory_keeps_entity_bm25_offline_after_construction(monkeypatch, tmp_path):
    """Lazy entity linking must retain sparse vectors after constructor env cleanup."""
    import json
    import numpy as np
    import fastembed
    from mem0.memory import main as memory_main
    from plugins.memory.mem0._backend import OSSBackend

    cache = tmp_path / "bm25-cache"
    cache.mkdir()
    for key in ("FASTEMBED_CACHE_PATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    environment = dict(os.environ)

    def offline_preflight(config):
        os.environ["FASTEMBED_CACHE_PATH"] = config["cache_path"]
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    class OfflineSparseEncoder:
        list_supported_models = staticmethod(fastembed.SparseTextEmbedding.list_supported_models)

        def __init__(self, **kwargs):
            if os.environ.get("FASTEMBED_CACHE_PATH") != str(cache) or os.environ.get("HF_HUB_OFFLINE") != "1":
                raise RuntimeError("offline BM25 cache was not bound")

        def embed(self, texts):
            return [SimpleNamespace(indices=np.array([7]), values=np.array([1.0])) for _ in texts]

    class Embeddings:
        def embed(self, text, memory_action):
            return [1.0, 0.0, 0.0]

        def embed_batch(self, texts, memory_action):
            return [self.embed(text, memory_action) for text in texts]

    class ExtractionLLM:
        def generate_response(self, **kwargs):
            return json.dumps({"memory": [{"text": "Alice likes tea."}]})

    monkeypatch.setattr("plugins.memory.mem0._local_hybrid.assert_local_hybrid_runtime_ready", offline_preflight)
    monkeypatch.setattr(fastembed, "SparseTextEmbedding", OfflineSparseEncoder)
    monkeypatch.setattr(memory_main.EmbedderFactory, "create", lambda *_a, **_kw: Embeddings())
    monkeypatch.setattr(memory_main.LlmFactory, "create", lambda *_a, **_kw: ExtractionLLM())
    monkeypatch.setattr(memory_main, "lemmatize_for_bm25", lambda text: text)
    monkeypatch.setattr(memory_main, "extract_entities_batch", lambda texts: [[("PERSON", "Alice")] for _ in texts])
    monkeypatch.setattr(memory_main, "capture_event", lambda *_a, **_kw: None)

    backend = OSSBackend({
        "llm": {"provider": "ollama", "config": {"model": "test"}},
        "embedder": {"provider": "ollama", "config": {"model": "test", "embedding_dims": 3}},
        "vector_store": {"provider": "qdrant", "config": {"path": str(tmp_path / "qdrant"), "collection_name": "isolated"}},
        "history_db_path": str(tmp_path / "history.sqlite"),
        "hybrid": {"provider": "fastembed", "model": "Qdrant/bm25", "cache_path": str(cache), "local_files_only": True, "spacy_model": "en_core_web_sm"},
    })
    try:
        assert dict(os.environ) == environment
        result = backend.add([{"role": "user", "content": "Alice likes tea."}], user_id="test-only", agent_id="hermes", infer=True)
        assert len(result["results"]) == 1
        entity_rows, _ = backend._memory.entity_store.client.scroll("isolated_entities", with_vectors=True)
        assert len(entity_rows) == 1
        assert entity_rows[0].payload["linked_memory_ids"] == [result["results"][0]["id"]]
        assert "bm25" in entity_rows[0].vector
        assert dict(os.environ) == environment
    finally:
        backend.close()


@pytest.fixture
def extraction_backend(monkeypatch, tmp_path):
    """Real Mem0/Qdrant/SQLite with only external LLM and embeddings substituted."""
    import openai
    from mem0.memory import main as memory_main
    from plugins.memory.mem0._backend import OSSBackend

    import fastembed
    import numpy as np

    class SparseEmbeddings:
        list_supported_models = staticmethod(fastembed.SparseTextEmbedding.list_supported_models)

        def __init__(self, **kwargs):
            pass

        def embed(self, texts):
            return [SimpleNamespace(indices=np.array([1]), values=np.array([1.0])) for _ in texts]

    monkeypatch.setattr(fastembed, "SparseTextEmbedding", SparseEmbeddings)
    replies = []
    requests = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **params):
            requests.append(params)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply, tool_calls=None))])

    class Embeddings:
        def embed(self, text, memory_action):
            return [1.0, 0.0, 0.0]

        def embed_batch(self, texts, memory_action):
            return [self.embed(text, memory_action) for text in texts]

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(memory_main.EmbedderFactory, "create", lambda *_a, **_kw: Embeddings())
    monkeypatch.setattr(memory_main, "extract_entities_batch", lambda texts: [[] for _ in texts])
    monkeypatch.setattr(memory_main, "capture_event", lambda *_a, **_kw: None)
    backend = OSSBackend({
        "llm": {"provider": "openai", "config": {"model": "test", "api_key": "test-only", "openai_base_url": "http://test.invalid/v1"}},
        "embedder": {"provider": "ollama", "config": {"model": "test", "embedding_dims": 3}},
        "vector_store": {"provider": "qdrant", "config": {"path": str(tmp_path / "qdrant"), "collection_name": "extraction"}},
        "history_db_path": str(tmp_path / "history.sqlite"),
    })
    yield backend, replies, requests
    backend.close()


def test_inferred_add_retries_message_list_and_saves_only_extracted_fact(extraction_backend):
    backend, replies, requests = extraction_backend
    replies.extend(['[{"role":"user","content":"Alice likes tea."}]', '{"memory":[{"id":"0","text":"Alice likes tea."}]}'])
    result = backend.add([{"role": "user", "content": "Alice likes tea."}], user_id="test-only", agent_id="hermes", infer=True)
    assert [row["memory"] for row in result["results"]] == ["Alice likes tea."]
    assert [row["memory"] for row in backend.search("tea", filters={"user_id": "test-only"})] == ["Alice likes tea."]
    assert len(requests) == 2
    assert all(request["response_format"]["type"] == "json_schema" for request in requests)


@pytest.mark.parametrize("bad_response", ['[]', '{"memory":[{"role":"user","content":"not a fact"}]}', '{"memory":null}', RuntimeError("local endpoint unavailable")])
def test_inferred_add_reports_invalid_extraction_and_next_turn_can_succeed(extraction_backend, bad_response):
    backend, replies, requests = extraction_backend
    replies.extend(['[]', bad_response])
    with pytest.raises(ValueError, match="Mem0 extraction failed"):
        backend.add([{"role": "user", "content": "Alice likes tea."}], user_id="test-only", agent_id="hermes", infer=True)
    assert backend.search("tea", filters={"user_id": "test-only"}) == []
    assert len(requests) == 2
    # A valid empty result is not an error, and failures must not leak to the next turn.
    replies.append('{"memory":[]}')
    assert backend.add([{"role": "user", "content": "Hello."}], user_id="test-only", agent_id="hermes", infer=True) == {"results": []}
    # Explicit memory writes do not need an extraction request.
    result = backend.add([{"role": "user", "content": "Alice likes tea."}], user_id="test-only", agent_id="hermes", infer=False)
    assert result["results"][0]["memory"] == "Alice likes tea."
    assert len(requests) == 3
