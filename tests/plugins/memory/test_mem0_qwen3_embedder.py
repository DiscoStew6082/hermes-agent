"""Behavioral contract for the official Mem0 plugin's local Qwen3 embedder."""

from __future__ import annotations

import math
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from plugins.memory.mem0._qwen3_embedder import (
    QWEN3_EMBEDDING_DIMENSIONS,
    QWEN3_EMBEDDING_MODEL_ID,
    QWEN3_EMBEDDING_REVISION,
    Qwen3Embedding,
)


class RecordingEncoder:
    def __init__(self, dimensions: int = QWEN3_EMBEDDING_DIMENSIONS):
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(index) for index in range(self.dimensions)] for _ in texts]


def _config(model_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        model=str(model_path),
        embedding_dims=QWEN3_EMBEDDING_DIMENSIONS,
        model_kwargs={"local_files_only": True},
    )


def _snapshot(tmp_path: Path) -> Path:
    path = (
        tmp_path
        / "models--Qwen--Qwen3-Embedding-4B"
        / "snapshots"
        / QWEN3_EMBEDDING_REVISION
    )
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": QWEN3_EMBEDDING_DIMENSIONS,
        "model_type": "qwen3",
    }))
    return path


def test_local_qwen3_uses_asymmetric_personal_memory_embeddings(tmp_path):
    encoder = RecordingEncoder()
    embedder = Qwen3Embedding(
        _config(_snapshot(tmp_path)),
        encoder_factory=lambda _path: encoder,
    )

    add_vector = embedder.embed("Stewart prefers dark mode.", "add")
    search_vector = embedder.embed("What display theme does Stewart prefer?", "search")
    update_vectors = embedder.embed_batch(
        ["Stewart prefers dark mode.", "Stewart uses Android."],
        "update",
    )

    assert len(add_vector) == QWEN3_EMBEDDING_DIMENSIONS
    assert len(search_vector) == QWEN3_EMBEDDING_DIMENSIONS
    assert len(update_vectors) == 2
    assert encoder.calls == [
        ["Stewart prefers dark mode."],
        [
            "Instruct: Given a personal memory search query, retrieve relevant "
            "facts, preferences, decisions, and context about the user\n"
            "Query:What display theme does Stewart prefer?"
        ],
        ["Stewart prefers dark mode.", "Stewart uses Android."],
    ]


def test_local_qwen3_rejects_remote_capable_or_invalid_embeddings(tmp_path):
    snapshot = _snapshot(tmp_path)
    remote_capable = _config(snapshot)
    remote_capable.model_kwargs = {}
    with pytest.raises(ValueError, match="local_files_only"):
        Qwen3Embedding(remote_capable, encoder_factory=lambda _path: RecordingEncoder())

    wrong_size = Qwen3Embedding(
        _config(snapshot),
        encoder_factory=lambda _path: RecordingEncoder(dimensions=3),
    )
    with pytest.raises(ValueError, match="2560 dimensions"):
        wrong_size.embed("memory", "add")

    nonfinite_encoder = RecordingEncoder()
    nonfinite_encoder.encode = lambda _texts: [  # type: ignore[method-assign]
        [math.nan] * QWEN3_EMBEDDING_DIMENSIONS
    ]
    nonfinite = Qwen3Embedding(
        _config(snapshot),
        encoder_factory=lambda _path: nonfinite_encoder,
    )
    with pytest.raises(ValueError, match="non-finite"):
        nonfinite.embed("memory", "search")


def test_local_qwen3_rejects_the_wrong_snapshot_identity(tmp_path):
    wrong_snapshot = tmp_path / "some-other-embedding-model"
    wrong_snapshot.mkdir()
    (wrong_snapshot / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": QWEN3_EMBEDDING_DIMENSIONS,
        "model_type": "qwen3",
    }))

    with pytest.raises(ValueError, match="locked Qwen3-Embedding-4B snapshot"):
        Qwen3Embedding(
            _config(wrong_snapshot),
            encoder_factory=lambda _path: RecordingEncoder(),
        )


def test_local_qwen3_model_contract_is_pinned():
    assert QWEN3_EMBEDDING_MODEL_ID == "Qwen/Qwen3-Embedding-4B"
    assert QWEN3_EMBEDDING_REVISION == "5cf2132abc99cad020ac570b19d031efec650f2b"
    assert QWEN3_EMBEDDING_DIMENSIONS == 2560
