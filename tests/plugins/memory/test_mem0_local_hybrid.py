"""Contract for the official Mem0 plugin's offline spaCy/BM25 runtime."""

from __future__ import annotations

import os
import sys
import types

import pytest

from plugins.memory.mem0._local_hybrid import (
    FASTEMBED_MODEL,
    FASTEMBED_VERSION,
    SPACY_MODEL,
    SPACY_MODEL_VERSION,
    SPACY_VERSION,
    LocalHybridRuntimeError,
    assert_local_hybrid_runtime_ready,
)


def _config(cache_path):
    return {
        "provider": "fastembed",
        "model": "Qdrant/bm25",
        "cache_path": str(cache_path),
        "local_files_only": True,
        "spacy_model": "en_core_web_sm",
    }


def test_local_hybrid_runtime_is_pinned_and_forced_offline(tmp_path, monkeypatch):
    versions = {
        "fastembed": "0.8.0",
        "spacy": "3.8.14",
        "en-core-web-sm": "3.8.0",
    }
    monkeypatch.setattr("importlib.metadata.version", versions.__getitem__)

    fake_spacy = types.ModuleType("spacy")
    fake_spacy.util = types.SimpleNamespace(is_package=lambda name: name == "en_core_web_sm")
    fake_spacy.load = lambda *args, **kwargs: (lambda text: [text])

    class SparseResult:
        indices = [1]
        values = [1.0]

    class SparseTextEmbedding:
        def __init__(self, **kwargs):
            assert kwargs == {
                "model_name": "Qdrant/bm25",
                "cache_dir": str(tmp_path.resolve()),
                "local_files_only": True,
            }

        def embed(self, texts):
            assert texts == ["hermes local hybrid preflight"]
            return [SparseResult()]

    fake_fastembed = types.ModuleType("fastembed")
    fake_fastembed.SparseTextEmbedding = SparseTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spacy", fake_spacy)
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)

    result = assert_local_hybrid_runtime_ready(_config(tmp_path))

    assert result == {
        "status": "ready",
        "provider": "fastembed",
        "model": "Qdrant/bm25",
        "spacy_model": "en_core_web_sm",
        "local_files_only": True,
        "network_used": False,
    }
    assert os.environ["FASTEMBED_CACHE_PATH"] == str(tmp_path.resolve())
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert FASTEMBED_MODEL == "Qdrant/bm25"
    assert FASTEMBED_VERSION == "0.8.0"
    assert SPACY_MODEL == "en_core_web_sm"
    assert SPACY_MODEL_VERSION == "3.8.0"
    assert SPACY_VERSION == "3.8.14"


def test_local_hybrid_rejects_missing_cache_or_remote_capable_config(tmp_path):
    missing = _config(tmp_path / "missing")
    with pytest.raises(LocalHybridRuntimeError, match="cache directory is missing"):
        assert_local_hybrid_runtime_ready(missing)

    remote_capable = _config(tmp_path)
    remote_capable["local_files_only"] = False
    with pytest.raises(LocalHybridRuntimeError, match="local_files_only=true"):
        assert_local_hybrid_runtime_ready(remote_capable)
