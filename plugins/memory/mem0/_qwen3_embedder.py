"""Pinned local Qwen3 embedder for Mem0's asymmetric retrieval actions."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import threading
from typing import Callable, Literal, Protocol, Sequence


QWEN3_EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-4B"
QWEN3_EMBEDDING_REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"
QWEN3_EMBEDDING_DIMENSIONS = 2560
QWEN3_MAX_INPUT_TOKENS = 8192
QWEN3_PERSONAL_MEMORY_QUERY_INSTRUCTION = (
    "Given a personal memory search query, retrieve relevant facts, preferences, "
    "decisions, and context about the user"
)
_MEM0_HUGGINGFACE_CLASS = "plugins.memory.mem0._qwen3_embedder.Qwen3Embedding"
_FACTORY_LOCK = threading.RLock()
_QWEN3_CACHE_DIRECTORY = "models--Qwen--Qwen3-Embedding-4B"


MemoryAction = Literal["add", "search", "update"]


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


def validate_qwen3_snapshot(model_path: Path) -> Path:
    """Return the resolved path only for the locked local Qwen3 snapshot."""

    resolved = model_path.expanduser().resolve(strict=True)
    if not resolved.is_dir() or (
        resolved.name != QWEN3_EMBEDDING_REVISION
        or resolved.parent.name != "snapshots"
        or resolved.parent.parent.name != _QWEN3_CACHE_DIRECTORY
    ):
        raise ValueError("embedder model must be the locked Qwen3-Embedding-4B snapshot")
    try:
        model_config = json.loads((resolved / "config.json").read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Qwen3 embedder model metadata is unavailable") from exc
    if not isinstance(model_config, dict) or (
        model_config.get("architectures") != ["Qwen3ForCausalLM"]
        or model_config.get("hidden_size") != QWEN3_EMBEDDING_DIMENSIONS
        or model_config.get("model_type") != "qwen3"
    ):
        raise ValueError("embedder model metadata does not match selected Qwen3")
    return resolved


def _format_text(text: str, memory_action: MemoryAction | None) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("embedding text must be a non-empty string")
    if memory_action == "search":
        return (
            f"Instruct: {QWEN3_PERSONAL_MEMORY_QUERY_INSTRUCTION}\n"
            f"Query:{text}"
        )
    if memory_action in {"add", "update"}:
        return text
    raise ValueError("memory_action must be add, search, or update")


class _TransformersQwen3Encoder:
    def __init__(self, model_path: Path) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        dtype = torch.float16 if device in {"mps", "cuda"} else torch.float32
        self._torch = torch
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
            padding_side="left",
        )
        self._model = AutoModel.from_pretrained(
            str(model_path),
            local_files_only=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        self._model.eval()
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> list[list[float]]:
        torch = self._torch
        with self._lock, torch.inference_mode():
            batch = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=QWEN3_MAX_INPUT_TOKENS,
                return_tensors="pt",
            )
            batch = {key: value.to(self._device) for key, value in batch.items()}
            output = self._model(**batch, return_dict=True)
            hidden = output.last_hidden_state
            attention_mask = batch["attention_mask"]
            if int(attention_mask[:, -1].sum().item()) == attention_mask.shape[0]:
                pooled = hidden[:, -1]
            else:
                sequence_lengths = attention_mask.sum(dim=1) - 1
                pooled = hidden[
                    torch.arange(hidden.shape[0], device=self._device),
                    sequence_lengths,
                ]
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            return normalized.float().cpu().tolist()


class Qwen3Embedding:
    """Mem0 embedder implementing Qwen3's asymmetric retrieval contract."""

    def __init__(
        self,
        config: object,
        *,
        encoder_factory: Callable[[Path], Encoder] = _TransformersQwen3Encoder,
    ) -> None:
        model = getattr(config, "model", None)
        dimensions = getattr(config, "embedding_dims", None)
        model_kwargs = getattr(config, "model_kwargs", None)
        if not isinstance(model, str) or not model:
            raise ValueError("Qwen3 embedder requires an absolute local model path")
        if dimensions != QWEN3_EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Qwen3 embedder embedding_dims must be {QWEN3_EMBEDDING_DIMENSIONS}"
            )
        if model_kwargs != {"local_files_only": True}:
            raise ValueError("Qwen3 embedder requires only local_files_only=true")
        model_path = Path(model).expanduser()
        if not model_path.is_absolute():
            raise ValueError("Qwen3 embedder model must be an existing absolute directory")
        try:
            resolved_model_path = validate_qwen3_snapshot(model_path)
        except FileNotFoundError as exc:
            raise ValueError(
                "Qwen3 embedder model must be an existing absolute directory"
            ) from exc
        self.config = config
        self._encoder = encoder_factory(resolved_model_path)

    @staticmethod
    def _validated_vectors(
        vectors: Sequence[Sequence[float]],
        *,
        expected_count: int,
    ) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise ValueError(
                f"Qwen3 embedder returned {len(vectors)} vectors for {expected_count} texts"
            )
        validated: list[list[float]] = []
        for vector in vectors:
            if len(vector) != QWEN3_EMBEDDING_DIMENSIONS:
                raise ValueError(
                    "Qwen3 embedder must return exactly "
                    f"{QWEN3_EMBEDDING_DIMENSIONS} dimensions"
                )
            values = [float(value) for value in vector]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Qwen3 embedder returned a non-finite vector")
            validated.append(values)
        return validated

    def embed(
        self,
        text: str,
        memory_action: MemoryAction | None = None,
    ) -> list[float]:
        formatted = _format_text(text, memory_action)
        return self._validated_vectors(
            self._encoder.encode([formatted]),
            expected_count=1,
        )[0]

    def embed_batch(
        self,
        texts: Sequence[str],
        memory_action: MemoryAction | None = "add",
    ) -> list[list[float]]:
        if not texts:
            return []
        formatted = [_format_text(text, memory_action) for text in texts]
        return self._validated_vectors(
            self._encoder.encode(formatted),
            expected_count=len(formatted),
        )


def install_qwen3_embedder_for_memory_construction(
    memory_config: dict[str, object],
    *,
    memory_constructor: Callable[[dict[str, object]], object],
    embedder_factory: object,
) -> object:
    """Construct Mem0 with a temporary, process-scoped HF factory override."""

    provider_to_class = getattr(embedder_factory, "provider_to_class")
    original = provider_to_class.get("huggingface")
    if not isinstance(original, str):
        raise RuntimeError("Mem0 Hugging Face embedder factory contract changed")
    with _FACTORY_LOCK:
        provider_to_class["huggingface"] = _MEM0_HUGGINGFACE_CLASS
        try:
            return memory_constructor(deepcopy(memory_config))
        finally:
            provider_to_class["huggingface"] = original
