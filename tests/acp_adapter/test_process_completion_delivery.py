"""Terminal background-process completions reach their owning ACP conversation.

The ACP completion consumer historically drained only ``async_delegation`` events, so a
``terminal(background=True, notify_on_complete=True)`` run in an ACP session queued its
completion forever: the notification could never start a turn. These tests pin the
session-key ownership extension for ordinary ``completion`` events.
"""

import asyncio

import pytest
from acp.schema import TextContentBlock

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from tools.process_registry import process_registry


MARKER = "cobalt-completion-918"


async def eventually(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


class Editor:
    def __init__(self):
        self.messages = []

    async def session_update(self, session_id, update):
        content = getattr(update, "content", None)
        if content is not None and getattr(update, "session_update", "") == "agent_message_chunk":
            self.messages.append((session_id, content.text))

    async def request_permission(self, **kwargs):
        raise AssertionError("The offline agent requests no permissions")


class OfflineParent:
    """Replace only model execution; the queue, ownership and delivery path stay real."""

    model = "offline-acp"
    _supports_active_turn_redirect = True

    def __init__(self):
        self.seen_background = []

    def run_conversation(self, *, user_message, conversation_history, persist_user_message, **kwargs):
        self.seen_background.append(str(persist_user_message))
        answer = "Completion noted: " + MARKER if MARKER in str(persist_user_message) else "Idle."
        return {"final_response": answer, "messages": [
            *conversation_history,
            {"role": "user", "content": persist_user_message},
            {"role": "assistant", "content": answer},
        ]}


def completion_event(session_key, session_id, command):
    """The same shape ``ProcessRegistry._publish_finished`` queues."""
    return {
        "type": "completion",
        "session_id": session_id,
        "session_key": session_key,
        "task_id": f"session:{session_key}" if session_key else "",
        "owner_task_id": f"session:{session_key}" if session_key else "",
        "command": command,
        "exit_code": 0,
        "completion_reason": "exited",
        "termination_source": "",
        "output": f"done {MARKER}\n",
        "started_at": 0.0,
    }


@pytest.mark.asyncio
async def test_process_completion_reaches_its_acp_conversation(tmp_path, caplog):
    process_registry.completion_queue.queue.clear()
    parent, editor = OfflineParent(), Editor()
    server = HermesACPAgent(SessionManager(agent_factory=lambda: parent))
    server.on_connect(editor)
    try:
        session = await server.new_session(cwd=str(tmp_path))
        sid = session.session_id

        # Keyed foreign completions must remain pending, not leak into this editor.
        process_registry.completion_queue.put(
            completion_event("another-acp-session", "proc_foreign111", "/bin/echo FOREIGN"))
        foreign_origin = completion_event("", "proc_origin918", "/bin/echo FOREIGN_ORIGIN")
        foreign_origin["origin_ui_session_id"] = "another-acp-session"
        process_registry.completion_queue.put(foreign_origin)
        legacy = completion_event("", "proc_legacy918", "/bin/echo LEGACY")
        del legacy["session_key"]
        legacy["output"] = "LEGACY"
        process_registry.completion_queue.put(legacy)
        process_registry.completion_queue.put(
            completion_event(sid, "proc_owned918", f"/bin/echo {MARKER}"))

        await eventually(lambda: any(MARKER in text for _, text in editor.messages))
        delivered = [(owner, text) for owner, text in editor.messages if MARKER in text]
        assert len(delivered) == 1 and delivered[0][0] == sid
        assert "FOREIGN" not in "".join(text for _, text in editor.messages)
        assert any(MARKER in message for message in parent.seen_background)
        assert not any("LEGACY" in message for message in parent.seen_background)
        assert any("ownerless" in record.message and "proc_legacy918" in record.message
                   for record in caplog.records)

        # The foreign event was re-queued for its owner, never consumed here.
        remaining = list(process_registry.completion_queue.queue)
        assert [evt["session_id"] for evt in remaining] == ["proc_foreign111", "proc_origin918"]
        # (Wake persistence into the transcript is pinned by test_delegation_delivery.)
    finally:
        close = getattr(server, "aclose", None)
        if close is not None:
            await close()
        process_registry.completion_queue.queue.clear()