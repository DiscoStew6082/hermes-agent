"""Pinned offline spaCy/BM25 preflight for local Mem0 hybrid retrieval."""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
from typing import Any


FASTEMBED_MODEL = "Qdrant/bm25"
FASTEMBED_VERSION = "0.8.0"
SPACY_MODEL = "en_core_web_sm"
SPACY_MODEL_VERSION = "3.8.0"
SPACY_VERSION = "3.8.14"


class LocalHybridRuntimeError(RuntimeError):
    pass


def _require_version(distribution: str, expected: str) -> None:
    try:
        installed = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError as exc:
        raise LocalHybridRuntimeError(
            f"required local hybrid dependency {distribution} is not installed"
        ) from exc
    if installed != expected:
        raise LocalHybridRuntimeError(
            f"local hybrid dependency {distribution} must be exactly {expected}"
        )


def assert_local_hybrid_runtime_ready(config: dict[str, Any]) -> dict[str, object]:
    """Prove the pinned spaCy/BM25 stack is usable without network access."""

    if config.get("provider") != "fastembed" or config.get("model") != FASTEMBED_MODEL:
        raise LocalHybridRuntimeError(
            "local hybrid provider and model must be fastembed Qdrant/bm25"
        )
    if config.get("local_files_only") is not True:
        raise LocalHybridRuntimeError("local hybrid runtime requires local_files_only=true")
    if config.get("spacy_model") != SPACY_MODEL:
        raise LocalHybridRuntimeError(
            f"local hybrid spaCy model must be {SPACY_MODEL}"
        )

    cache_value = config.get("cache_path")
    if not isinstance(cache_value, str):
        raise LocalHybridRuntimeError("local hybrid cache_path must be an absolute path")
    cache_path = Path(cache_value).expanduser()
    if not cache_path.is_absolute():
        raise LocalHybridRuntimeError("local hybrid cache_path must be an absolute path")
    resolved_cache = cache_path.resolve()
    if not resolved_cache.is_dir():
        raise LocalHybridRuntimeError("local hybrid cache directory is missing")

    os.environ["FASTEMBED_CACHE_PATH"] = str(resolved_cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    _require_version("fastembed", FASTEMBED_VERSION)
    _require_version("spacy", SPACY_VERSION)
    _require_version("en-core-web-sm", SPACY_MODEL_VERSION)

    try:
        import spacy
        from fastembed import SparseTextEmbedding
    except ImportError as exc:
        raise LocalHybridRuntimeError(
            "pinned local hybrid dependencies could not be imported"
        ) from exc
    if not spacy.util.is_package(SPACY_MODEL):
        raise LocalHybridRuntimeError("pinned spaCy model package is unavailable")
    try:
        nlp = spacy.load(SPACY_MODEL, disable=["ner", "parser"])
        lemmas = nlp("Memories are preferred.")
    except Exception as exc:
        raise LocalHybridRuntimeError(
            "pinned spaCy model failed its offline preflight"
        ) from exc
    if not lemmas:
        raise LocalHybridRuntimeError("pinned spaCy model returned no tokens")

    try:
        encoder = SparseTextEmbedding(
            model_name=FASTEMBED_MODEL,
            cache_dir=str(resolved_cache),
            local_files_only=True,
        )
        encoded = list(encoder.embed(["hermes local hybrid preflight"]))
    except Exception as exc:
        raise LocalHybridRuntimeError(
            "pinned BM25 model is not available in the offline cache"
        ) from exc
    if len(encoded) != 1 or len(encoded[0].indices) == 0:
        raise LocalHybridRuntimeError("pinned BM25 model returned an invalid sparse vector")

    return {
        "status": "ready",
        "provider": "fastembed",
        "model": FASTEMBED_MODEL,
        "spacy_model": SPACY_MODEL,
        "local_files_only": True,
        "network_used": False,
    }
