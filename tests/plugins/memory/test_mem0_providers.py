"""Tests for OSS provider definitions and validation."""

import json

import pytest

from plugins.memory.mem0._oss_providers import (
    LLM_PROVIDERS,
    EMBEDDER_PROVIDERS,
    VECTOR_PROVIDERS,
    KNOWN_DIMS,
    validate_oss_config,
)


class TestProviderDefinitions:

    def test_llm_providers_have_required_keys(self):
        for pid, p in LLM_PROVIDERS.items():
            assert "label" in p
            assert "needs_key" in p
            assert "default_model" in p

    def test_embedder_providers_have_required_keys(self):
        for pid, p in EMBEDDER_PROVIDERS.items():
            assert "label" in p
            assert "needs_key" in p
            assert "default_model" in p
            assert "dims" in p


    def test_vector_providers_have_required_keys(self):
        for pid, p in VECTOR_PROVIDERS.items():
            assert "label" in p
            assert "default_config" in p


    def test_known_dims_covers_defaults(self):
        for pid, p in EMBEDDER_PROVIDERS.items():
            assert p["default_model"] in KNOWN_DIMS


class TestValidation:

    def test_valid_openai_config(self):
        cfg = {
            "llm": {"provider": "openai", "config": {"model": "gpt-4o-mini"}},
            "embedder": {"provider": "openai", "config": {"model": "text-embedding-3-small"}},
            "vector_store": {"provider": "qdrant", "config": {"path": "/tmp/test"}},
        }
        errors = validate_oss_config(cfg)
        assert errors == []

    def test_local_qwen3_requires_an_existing_absolute_snapshot(self, tmp_path):
        snapshot = (
            tmp_path
            / "models--Qwen--Qwen3-Embedding-4B"
            / "snapshots"
            / "5cf2132abc99cad020ac570b19d031efec650f2b"
        )
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text(json.dumps({
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 2560,
            "model_type": "qwen3",
        }))
        cfg = {
            "llm": {"provider": "openai", "config": {"model": "local-llm"}},
            "embedder": {
                "provider": "qwen3_huggingface",
                "config": {
                    "model": str(snapshot),
                    "embedding_dims": 2560,
                    "model_kwargs": {"local_files_only": True},
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {"url": "http://127.0.0.1:6333"},
            },
        }
        assert validate_oss_config(cfg) == []

        cfg["embedder"]["config"]["model"] = str(tmp_path)
        errors = validate_oss_config(cfg)
        assert any("locked Qwen3-Embedding-4B snapshot" in error for error in errors)

    def test_local_qwen3_rejects_remote_capable_model_kwargs(self, tmp_path):
        cfg = {
            "llm": {"provider": "openai", "config": {"model": "local-llm"}},
            "embedder": {
                "provider": "qwen3_huggingface",
                "config": {
                    "model": str(tmp_path),
                    "embedding_dims": 2560,
                    "model_kwargs": {},
                },
            },
            "vector_store": {"provider": "qdrant", "config": {}},
        }
        errors = validate_oss_config(cfg)
        assert any("local_files_only" in error for error in errors)

    def test_unknown_llm_provider(self):
        cfg = {
            "llm": {"provider": "gemini", "config": {}},
            "embedder": {"provider": "openai", "config": {}},
            "vector_store": {"provider": "qdrant", "config": {}},
        }
        errors = validate_oss_config(cfg)
        assert any("llm" in e.lower() for e in errors)


    def test_missing_llm_section(self):
        cfg = {
            "embedder": {"provider": "openai", "config": {}},
            "vector_store": {"provider": "qdrant", "config": {}},
        }
        errors = validate_oss_config(cfg)
        assert any("llm" in e.lower() for e in errors)

    def test_pgvector_needs_user(self):
        cfg = {
            "llm": {"provider": "openai", "config": {}},
            "embedder": {"provider": "openai", "config": {}},
            "vector_store": {"provider": "pgvector", "config": {"host": "localhost"}},
        }
        errors = validate_oss_config(cfg)
        assert any("user" in e.lower() for e in errors)
