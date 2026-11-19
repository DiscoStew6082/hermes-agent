"""Detached completion delivery over the real ACP SDK stdio transport."""

import asyncio
import json
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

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
BARRIER_MARKER = "wire-terminal-barrier-3e2"


def run_terminal(session_key, parent_session_id, marker=TERMINAL_MARKER):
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
        child.stdin.write(marker)
        child.stdin.close()
        wait_until(lambda: process._completion_event.is_set(), what="terminal exit publication")
        return process.id


class OfflineModel:
    model = "offline-acp"
    _supports_active_turn_redirect = True

    def run_conversation(self, *, user_message, conversation_history, persist_user_message, **kwargs):
        if user_message in ("start terminal", "start terminal and poll", "start barrier terminal"):
            self.process_id = run_terminal(
                get_session_env("HERMES_SESSION_KEY"), get_session_env("HERMES_SESSION_ID"),
                BARRIER_MARKER if user_message == "start barrier terminal" else TERMINAL_MARKER,
            )
            if user_message.endswith(" and poll"):
                assert process_registry.poll(self.process_id)["status"] == "exited"
            answer = "Started."
        else:
            if TERMINAL_MARKER in str(user_message) and (gate := os.getenv("TEST_TERMINAL_GATE")):
                Path(gate, "started").touch()
                wait_until(Path(gate, "release").is_file, what="test allows transcript admission")
            answer = next((f"Observed {marker}" for marker in (TERMINAL_MARKER, DELEGATION_MARKER, BARRIER_MARKER)
                           if marker in str(user_message)), "Ready.")
        return {"final_response": answer, "messages": [
            *conversation_history,
            {"role": "user", "content": persist_user_message},
            {"role": "assistant", "content": answer},
        ]}


class Editor:
    async def request_permission(self, **kwargs):
        raise AssertionError("The offline model must not request permissions")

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


@pytest.mark.asyncio
async def test_pending_terminal_completion_replays_after_full_owner_restart(tmp_path, agent_env):
    home = Path(agent_env["HERMES_HOME"])
    (home / "config.yaml").write_text("acp:\n  durable_terminal_completions: true\n")
    agent_env["TEST_TERMINAL_GATE"] = str(tmp_path)
    async with acp_session(agent_env) as (client, _):
        owner = (await client.new_session(cwd=str(tmp_path))).session_id
        await prompt(client, owner, "prepare persisted conversation")
    process_id = helper(agent_env, "seed-terminal", owner, str(tmp_path))
    receipt_path = home / "logs/process-results" / f"{process_id}.json"
    assert json.loads(receipt_path.read_text())["output"].strip() == TERMINAL_MARKER
    async with acp_session(agent_env) as (client, editor):
        foreign = (await client.new_session(cwd=str(tmp_path))).session_id
        await client.load_session(cwd=str(tmp_path), session_id=owner)
        expected = (owner, f"Observed {TERMINAL_MARKER}")
        try:
            await async_wait_until((tmp_path / "started").is_file, what="terminal completion replay on ACP wire")
            pending = json.loads(receipt_path.read_text())["acp_completion_pending"]
        finally:
            (tmp_path / "release").touch()
        await async_wait_until(lambda: expected in editor.chunks, what="terminal reply on ACP wire")
        await async_wait_until(lambda: "acp_completion_pending" not in json.loads(receipt_path.read_text()),
                               what="admitted terminal result settled")
        assert [(sid, chunk) for sid, chunk in editor.chunks if TERMINAL_MARKER in chunk] == [expected]
        assert not any(sid == foreign for sid, _ in editor.chunks)

    # Reconstruct the on-disk crash window: transcript committed, ACK not written.
    # The next startup must acknowledge without running a duplicate model turn.
    settled_record = json.loads(receipt_path.read_text())
    receipt_path.write_text(json.dumps({**settled_record, "acp_completion_pending": pending}))
    helper(agent_env, "seed-terminal", owner, str(tmp_path), "barrier")
    async with acp_session(agent_env) as (client, editor):
        await client.load_session(cwd=str(tmp_path), session_id=owner)
        await async_wait_until(lambda: (owner, f"Observed {BARRIER_MARKER}") in editor.chunks,
                               what="next terminal completion after second restart")
        assert "acp_completion_pending" not in json.loads(receipt_path.read_text())
        assert [chunk for _, chunk in editor.chunks if TERMINAL_MARKER in chunk] == [expected[1]]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True], ids=["unset", "eligibility"])
async def test_terminal_restart_ignores_nonpending_or_invalid_receipts(tmp_path, agent_env, enabled):
    home = Path(agent_env["HERMES_HOME"])
    if enabled:
        (home / "config.yaml").write_text("acp:\n  durable_terminal_completions: true\n")
    async with acp_session(agent_env) as (client, _):
        owner = (await client.new_session(cwd=str(tmp_path))).session_id
        await prompt(client, owner, "prepare persisted conversation")
    directory = home / "logs/process-results"
    process_id = helper(agent_env, "seed-terminal", owner, str(tmp_path), "poll" if enabled else "")
    raw_receipt = (directory / f"{process_id}.json").read_bytes()
    record = json.loads(raw_receipt)
    assert record["output"].strip() == TERMINAL_MARKER
    assert "acp_completion_pending" not in record  # No new fields when off; poll settles when on.
    if not enabled:
        # Base receipt bytes; only the run-specific identity/time/cwd vary.
        legacy = {
            "id": process_id, "command": "print fixture input", "cwd": os.getcwd(),
            "task_id": "", "owner_task_id": "", "session_key": owner,
            "parent_session_id": owner, "started_at": record["started_at"],
            "exit_code": 0, "completion_reason": "exited", "termination_source": "",
            "notify_on_complete": True, "output": TERMINAL_MARKER + "\n",
        }
        assert raw_receipt == json.dumps(legacy, indent=2, ensure_ascii=False).encode()
    if enabled:
        process_id = helper(agent_env, "seed-terminal", owner, str(tmp_path))
        raw_path = directory / f"{process_id}.json"
        record = json.loads(raw_path.read_text())
        raw_path.write_text("{corrupt json")
        pending = record["acp_completion_pending"]
        expired = time.time() - 8 * 24 * 60 * 60
        for suffix, changes in {
            "expired": {"started_at": expired - 1, "acp_completion_pending": {**pending, "finished_at": expired}},
            "child": {"owner_task_id": "sa-noise"},
            "different_owner": {"session_key": "another-session"},
            "no_notify": {"notify_on_complete": False},
            "no_key": {"session_key": ""},
            "bad_start": {"started_at": "yesterday"},
        }.items():
            other_id = f"proc_{suffix}"
            (directory / f"{other_id}.json").write_text(json.dumps({**record, "id": other_id, **changes}))
    if enabled:
        helper(agent_env, "seed-terminal", owner, str(tmp_path), "barrier")
    else:
        helper(agent_env, "seed-delegation", owner)
    marker = BARRIER_MARKER if enabled else DELEGATION_MARKER
    async with acp_session(agent_env) as (client, editor):
        await client.load_session(cwd=str(tmp_path), session_id=owner)
        await async_wait_until(lambda: (owner, f"Observed {marker}") in editor.chunks,
                               what="eligible completion on ACP wire")
        assert not any(TERMINAL_MARKER in text for _, text in editor.chunks)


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


def offline_server(agent_factory=OfflineModel):
    # Match the suite's offline inventory fixture in the fresh interpreter.
    class OfflinePicker:
        def with_overrides(self, **_kwargs):
            return self

    inventory.load_picker_context = OfflinePicker
    inventory.build_models_payload = lambda *_args, **_kwargs: {"providers": []}
    return HermesACPAgent(SessionManager(agent_factory=agent_factory))


def seed_terminal(owner, cwd, observe=""):
    model = OfflineModel()
    server = offline_server(lambda: model)
    # Connect before entering the loop, with no initialize RPC: the isolated
    # producer can finish its foreground turn without starting a consumer.
    server.on_connect(Editor())

    async def produce():
        await server.load_session(cwd=cwd, session_id=owner)
        action = {"poll": "start terminal and poll", "barrier": "start barrier terminal"}
        await prompt(server, owner, action.get(observe, "start terminal"))

    asyncio.run(produce())
    event, = list(process_registry.completion_queue.queue)
    assert event["type"] == "completion" and event["session_id"] == model.process_id
    return model.process_id


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "serve":
        asyncio.run(_serve(offline_server()))
    else:
        action = {"seed-delegation": seed_delegation, "seed-terminal": seed_terminal,
                  "receipt": receipt, "restore": process_registry.restore_completions}[mode]
        print(json.dumps(action(*args)))
