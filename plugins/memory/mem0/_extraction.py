"""Validate inferred-memory responses without changing other Mem0 LLM calls."""

from contextlib import contextmanager
from contextvars import ContextVar
import json

_failures: ContextVar[list[Exception] | None] = ContextVar("mem0_extraction_failures", default=None)

_RETRY_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "memory_extraction", "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False, "required": ["memory"],
            "properties": {"memory": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"}, "text": {"type": "string"},
                    "attributed_to": {"type": "string", "enum": ["user", "assistant"]},
                    "linked_memory_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "text", "attributed_to", "linked_memory_ids"],
            }}},
        },
    },
}


@contextmanager
def extraction_scope():
    # Mem0 catches LLM errors and returns an empty result. Carry failures back to
    # OSSBackend.add so Hermes can report them and apply its circuit breaker.
    failures = []
    token = _failures.set(failures)
    try:
        yield
        if failures:
            raise ValueError("Mem0 extraction failed; no inferred memories were saved") from failures[0]
    finally:
        _failures.reset(token)


def generate_extraction(request, messages):
    failures = _failures.get()
    if failures is None:
        return request(messages)
    try:
        return _generate_checked(request, messages)
    except Exception as exc:
        failures.append(exc)
        raise


def _generate_checked(request, messages):
    for attempt in range(2):
        response = request(messages, response_format=_RETRY_FORMAT if attempt else None)
        try:
            value = json.loads(response)
            if not isinstance(value, dict) or not isinstance(value.get("memory"), list):
                raise ValueError("expected an object containing a memory array")
            if any(not isinstance(item, dict) or not isinstance(item.get("text"), str)
                   or not item["text"].strip() for item in value["memory"]):
                raise ValueError("each memory must contain nonempty text")
            return response
        except (ValueError, TypeError) as exc:
            if attempt:
                raise ValueError("Mem0 extraction returned invalid memory JSON after one corrective retry") from exc
            messages = [*messages, {"role": "assistant", "content": response}, {
                "role": "user", "content": (
                    'That response has the wrong format. Extract facts from the original conversation; '
                    'do not repeat its role/content messages. Return only a JSON object with this structure: '
                    '{"memory": [{"id": "0", "text": "An extracted fact"}]}. '
                    'If there are no durable facts, return {"memory": []}. Never return a top-level array.'
                )}]
