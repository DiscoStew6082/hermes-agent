"""Detached completion delivery over the real ACP SDK stdio transport."""

import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager

import acp
import pytest
from acp.schema import TextContentBlock

from acp_adapter.entry import _serve
from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from gateway.session_context import get_session_env
from hermes_cli import inventory
from tests.waiting import async_wait_until, wait_until
from tools import async_delegation
from tools.process_registry import process_registry

TERMINAL_MARKER = "wire-terminal-output-7b8"
DELEGATION_MARKER = "wire-delegation-result-e93"


def run_terminal(session_key, parent_session_id):
    # EOF releases the actual OS process only after it is tracked. The result
    # marker is stdin data, not part of the displayed command.
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; print(sys.stdin.read().strip())"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as child:
        process = process_registry.adopt_local(
            child, command="print fixture input", cwd=os.getcwd(), session_key=session_key,
        )
        process.parent_session_id = parent_session_id
        child.stdin.write(TERMINAL_MARKER)
        child.stdin.close()
        wait_until(lambda: process._completion_event.is_set(), what="terminal exit publication")
        return process.id


class OfflineModel:
    model = "offline-acp"
    _supports_active_turn_redirect = True

    def run_conversation(self, *, user_message, conversation_history, persist_user_message, **kwargs):
        if user_message == "start terminal":
            run_terminal(get_session_env("HERMES_SESSION_KEY"), get_session_env("HERMES_SESSION_ID"))
            answer = "Started."
        else:
            answer = next((f"Observed {marker}" for marker in (TERMINAL_MARKER, DELEGATION_MARKER)
                           if marker in str(user_message)), "Ready.")
        return {"final_response": answer, "messages": [
            *conversation_history,
            {"role": "user", "content": persist_user_message},
            {"role": "assistant", "content": answer},
        ]}


class Editor:
    def __init__(self):
        self.chunks = []

    async def session_update(self, session_id, update, **kwargs):
        if getattr(update, "session_update", None) == "agent_message_chunk":
            self.chunks.append((session_id, update.content.text))


@pytest.fixture
def agent_env(tmp_path):
    home = tmp_path / "state"
    home.mkdir()
    return {**os.environ, "HERMES_HOME": str(home), "HERMES_ACP_SKIP_CONFIGURED_MCP": "1"}


@asynccontextmanager
async def acp_session(env):
    editor = Editor()
    async with asyncio.timeout(20), acp.spawn_agent_process(
        editor, sys.executable, "-m", __name__, "serve", env=env,
        use_unstable_protocol=True,
    ) as (client, process):
        await client.initialize(protocol_version=1)
        yield client, editor
    assert process.returncode is not None


async def prompt(client, session_id, text):
    response = await client.prompt(
        session_id=session_id, prompt=[TextContentBlock(type="text", text=text)],
    )
    assert response.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_terminal_completion_reaches_only_owner_over_stdio(tmp_path, agent_env):
    async with acp_session(agent_env) as (client, editor):
        foreign = (await client.new_session(cwd=str(tmp_path))).session_id
        owner = (await client.new_session(cwd=str(tmp_path))).session_id
        await prompt(client, owner, "start terminal")
        expected = (owner, f"Observed {TERMINAL_MARKER}")
        await async_wait_until(lambda: expected in editor.chunks, what="owned terminal result on ACP wire")
        assert [(sid, chunk) for sid, chunk in editor.chunks if TERMINAL_MARKER in chunk] == [expected]
        assert not any(sid == foreign for sid, _ in editor.chunks)


def helper(env, *args):
    result = subprocess.run(
        [sys.executable, "-m", __name__, *args], env=env, capture_output=True,
        text=True, timeout=20, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    return json.loads(result.stdout)


@pytest.mark.asyncio
async def test_pending_delegation_replays_over_stdio_after_owner_restart(tmp_path, agent_env):
    async with acp_session(agent_env) as (client, _):
        owner = (await client.new_session(cwd=str(tmp_path))).session_id
        await prompt(client, owner, "prepare persisted conversation")

    # This producer exits before any consumer connects. The replacement server
    # inherits only the profile directory, not the producer's queue or globals.
    delegation_id = helper(agent_env, "seed-delegation", owner)
    assert helper(agent_env, "receipt", delegation_id) == ["completed", "pending", 0]
    async with acp_session(agent_env) as (client, editor):
        foreign = (await client.new_session(cwd=str(tmp_path))).session_id
        await client.load_session(cwd=str(tmp_path), session_id=owner)
        expected = (owner, f"Observed {DELEGATION_MARKER}")
        await async_wait_until(lambda: expected in editor.chunks, what="replayed delegation on ACP wire")
        assert [(sid, chunk) for sid, chunk in editor.chunks if DELEGATION_MARKER in chunk] == [expected]
        assert not any(sid == foreign for sid, _ in editor.chunks)
    assert helper(agent_env, "receipt", delegation_id) == ["completed", "delivered", 1]
    assert helper(agent_env, "restore") == 0


def receipt(delegation_id):
    row = async_delegation.get_durable_delegation(delegation_id)
    return [row["state"], row["delivery_state"], row["delivery_attempts"]]


def seed_delegation(owner):
    handle = async_delegation.dispatch_async_delegation(
        goal="Return fixture result", context=None, toolsets=None, role="general", model=None,
        session_key=owner, parent_session_id=owner, origin_ui_session_id=owner,
        runner=lambda: {"status": "completed", "summary": DELEGATION_MARKER},
    )
    delegation_id = handle["delegation_id"]
    wait_until(lambda: receipt(delegation_id) == ["completed", "pending", 0], what="durable pending result")
    return delegation_id


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "serve":
        # Match the suite's offline inventory fixture in the fresh interpreter.
        class OfflinePicker:
            def with_overrides(self, **_kwargs):
                return self

        inventory.load_picker_context = OfflinePicker
        inventory.build_models_payload = lambda *_args, **_kwargs: {"providers": []}
        asyncio.run(_serve(HermesACPAgent(SessionManager(agent_factory=OfflineModel))))
    else:
        action = {"seed-delegation": seed_delegation, "receipt": receipt,
                  "restore": process_registry.restore_completions}[mode]
        print(json.dumps(action(*args)))
