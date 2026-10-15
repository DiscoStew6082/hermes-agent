"""Detached results cross the real ACP prompt/editor and durable-ledger boundaries."""

import asyncio
import json
import sqlite3
import threading

import pytest
from acp.schema import TextContentBlock

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from gateway.session_context import get_session_env, session_history_delivery_supported
from hermes_constants import get_hermes_home
from hermes_state import SessionDB
from tools import async_delegation as delegation
from tools.process_registry import process_registry


MARKER = "cobalt-delivery-715"


async def eventually(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


def ledger(delegation_id):
    with sqlite3.connect(get_hermes_home() / "state.db") as conn:
        return conn.execute(
            "SELECT state, delivery_state, delivery_attempts, event_json "
            "FROM async_delegations WHERE delegation_id=?", (delegation_id,),
        ).fetchone()


class Editor:
    def __init__(self):
        self.messages = []
        self.archive_db = None

    async def session_update(self, session_id, update):
        content = getattr(update, "content", None)
        if content is not None and getattr(update, "session_update", "") == "agent_message_chunk":
            if self.archive_db is not None and content.text == "ACP RESULT: " + MARKER:
                # Real storage compaction and a transport fault, after prompt persistence
                # but before its editor update/ledger settlement can be accepted.
                self.archive_db.archive_and_compact(session_id, [
                    {"role": "assistant", "content": "ACP RESULT: " + MARKER},
                ])
                self.archive_db = None
                raise ConnectionError("editor disconnected after the result was persisted")
            self.messages.append((session_id, content.text))

    async def request_permission(self, **kwargs):
        raise AssertionError("The offline agent requests no permissions")


class OfflineParent:
    """Replace only model execution; dispatch, queue, ownership and persistence stay real."""

    model = "offline-acp"
    _supports_active_turn_redirect = True

    def __init__(self):
        self.session_id = ""
        self.child_release = threading.Event()
        self.foreground_started = threading.Event()
        self.foreground_release = threading.Event()
        self.handle = None
        self.capabilities = []
        self.fail_notifications = False

    def redirect(self, _text):
        raise AssertionError("A detached result must not redirect foreground work")

    def child(self):
        assert self.child_release.wait(8), "test child was not released"
        return {"status": "completed", "summary": MARKER}

    def run_conversation(self, *, user_message, conversation_history, persist_user_message, **kwargs):
        self.capabilities.append(session_history_delivery_supported())
        self.session_id = self.session_id or get_session_env("HERMES_SESSION_ID")
        if user_message == "delegate":
            self.handle = delegation.dispatch_async_delegation(
                goal="Return the unique delivery marker", context=None, toolsets=None,
                role="general", model=self.model,
                session_key=get_session_env("HERMES_SESSION_KEY"), parent_session_id=self.session_id,
                origin_ui_session_id=get_session_env("HERMES_UI_SESSION_ID"), runner=self.child,
            )
            answer = "Delegated."
        elif user_message == "foreground":
            self.foreground_started.set()
            assert self.foreground_release.wait(8), "test foreground was not released"
            # The ACP ID stays fixed when a real model compresses its physical transcript.
            self.session_id = "compressed-physical-head"
            answer = "Foreground finished."
        elif MARKER in str(user_message):
            if self.fail_notifications:
                raise RuntimeError("offline model cannot accept the result")
            answer = "ACP RESULT: " + MARKER
        else:
            assert any(MARKER in str(message.get("content")) for message in conversation_history)
            answer = "Remembered " + MARKER
        return {"final_response": answer, "messages": [
            *conversation_history,
            {"role": "user", "content": persist_user_message},
            {"role": "assistant", "content": answer},
        ]}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [
    "idle", "foreground-and-compression", "model-failure-budget", "archived-receipt-after-editor-loss",
])
async def test_detached_result_reaches_only_its_acp_conversation(mode, tmp_path):
    delegation._reset_for_tests()
    process_registry.completion_queue.queue.clear()
    parent, editor = OfflineParent(), Editor()
    during_foreground = mode == "foreground-and-compression"
    parent.fail_notifications = mode == "model-failure-budget"
    db = SessionDB(db_path=get_hermes_home() / "state.db")
    if mode == "archived-receipt-after-editor-loss":
        editor.archive_db = db
    server = HermesACPAgent(SessionManager(agent_factory=lambda: parent, db=db))
    server.on_connect(editor)
    foreground = None
    try:
        session = await server.new_session(cwd=str(tmp_path))
        sid = session.session_id
        await server.prompt(prompt=[TextContentBlock(type="text", text="delegate")], session_id=sid)
        own_id = parent.handle["delegation_id"]

        # Unknown/missing/contradictory owners must remain pending, not leak into this editor.
        foreign_ids = []
        for key, ui_id in [("another-acp-session", ""), ("", ""), (sid, "another-acp-session")]:
            handle = delegation.dispatch_async_delegation(
                goal="Foreign result", context=None, toolsets=None, role="general", model=None,
                session_key=key, origin_ui_session_id=ui_id,
                runner=lambda: {"status": "completed", "summary": "FOREIGN SECRET"},
            )
            foreign_ids.append(handle["delegation_id"])
        await eventually(lambda: all(ledger(key)[0] == "completed" for key in foreign_ids))

        if during_foreground:
            foreground = asyncio.create_task(server.prompt(
                prompt=[TextContentBlock(type="text", text="foreground")], session_id=sid,
            ))
            await eventually(parent.foreground_started.is_set)
        parent.child_release.set()
        await eventually(lambda: ledger(own_id)[0] == "completed")
        if during_foreground:
            assert ledger(own_id)[1:3] == ("pending", 0)
            process_registry.completion_queue.put(json.loads(ledger(own_id)[3]))
            parent.foreground_release.set()
            await foreground

        if parent.fail_notifications:
            # An actual model rejection must converge, not refund itself into endless turns.
            await eventually(lambda: ledger(own_id)[1] == "dropped")
            assert not any("ACP RESULT:" in text for _, text in editor.messages)
            assert MARKER in ledger(own_id)[3], "the failed result remains queryable"
            return
        await eventually(lambda: ledger(own_id)[1] == "delivered")
        if mode == "archived-receipt-after-editor-loss":
            persisted = db.get_messages_as_conversation(sid, include_inactive=True)
            assert sum(m["role"] == "user" and MARKER in str(m.get("content")) for m in persisted) == 1
            await server.load_session(cwd=str(tmp_path), session_id=sid)
        assert [(owner, text) for owner, text in editor.messages if "ACP RESULT:" in text] == [
            (sid, "ACP RESULT: " + MARKER),
        ]
        assert all("FOREIGN SECRET" not in text for _, text in editor.messages)
        for foreign_id in foreign_ids:
            assert ledger(foreign_id)[1:3] == ("pending", 0)
        assert all(parent.capabilities), "ACP must explicitly own its server-history wake capability"
        assert any(MARKER in str(m.get("content")) for m in db.get_messages_as_conversation(sid))

        await server.prompt(prompt=[TextContentBlock(type="text", text="what happened?")], session_id=sid)
        assert (sid, "Remembered " + MARKER) in editor.messages
    finally:
        parent.child_release.set()
        parent.foreground_release.set()
        if foreground is not None:
            await foreground
        close = getattr(server, "aclose", None)
        if close is not None:
            await close()
        delegation._reset_for_tests()
        process_registry.completion_queue.queue.clear()
        db.close()
