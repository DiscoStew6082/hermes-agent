"""A gateway-owned terminal turn survives replacement of the actual gateway process."""
import asyncio
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from tests.acp_adapter.conftest import gateway_owner
from tests.acp_adapter.test_gateway_sessions import editor, viewer
from tests.gateway.fixtures.shared_authority_peer import ModelPeer
from tests.waiting import async_wait_until


class TerminalPeer(ModelPeer):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = request.get('messages')
        if not messages:
            self.server.metadata_requests.append((self.path, request))
            self.send_error(404)
            return
        self.server.requests.append(request)
        last_user = max(i for i, message in enumerate(messages) if message['role'] == 'user')
        text = str(messages[last_user]['content'])
        spawn = 'start terminal' in text and not any(m['role'] == 'tool' for m in messages[last_user + 1:])
        replay = 'TERMINAL_RESULT' in text
        if replay:
            self.server.replay_started.set()
            assert self.server.release_reply.wait(15), 'ACP viewer never released the model reply'
        message = {'role': 'assistant', 'content': 'REPLAY_RESPONSE' if replay else 'READY_RESPONSE'}
        if spawn:
            gate = shlex.quote(str(self.server.gate))
            command = f'for i in $(seq 30); do if test -f {gate}; then printf "TERMINAL_RESULT\\n"; exit; fi; sleep 1; done; exit 1'
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'background-job', 'type': 'function', 'function': {'name': 'terminal', 'arguments': json.dumps({
                    'command': command, 'background': True, 'notify_on_complete': True, 'pty': False})}}]}
        stream = request.get('stream')
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
        self.end_headers()
        finish = 'tool_calls' if spawn else 'stop'
        if stream:
            if spawn:
                message['tool_calls'][0]['index'] = 0
            for delta, reason in [(message, None), ({}, finish)]:
                self.wfile.write(('data: ' + json.dumps({'id': 'fixture', 'object': 'chat.completion.chunk',
                    'created': 1, 'model': 'fixture', 'choices': [{'index': 0, 'delta': delta,
                    'finish_reason': reason}]}) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self.wfile.write(json.dumps({'id': 'fixture', 'object': 'chat.completion', 'created': 1,
                'model': 'fixture', 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}]}).encode())


async def load(acp, tmp_path, *sessions):
    assert 'result' in await acp.rpc('initialize', protocolVersion=1, clientCapabilities={})
    for sid in sessions:
        loaded = await acp.rpc('session/load', cwd=str(tmp_path), sessionId=sid, mcpServers=[])
        assert 'result' in loaded, loaded


def replies(acp, text):
    chunks = {}
    for frame in acp.frames:
        if frame.get('method') != 'session/update':
            continue
        sid, update = frame['params']['sessionId'], frame['params']['update']
        if update.get('sessionUpdate') == 'agent_message_chunk':
            chunks[sid] = chunks.get(sid, '') + update.get('content', {}).get('text', '')
    return [sid for sid, content in chunks.items() for _ in range(content.count(text))]


@pytest.mark.platforms('posix')
@pytest.mark.asyncio
async def test_gateway_replays_terminal_after_owner_restart(tmp_path, model_peer):
    model_peer.RequestHandlerClass = TerminalPeer
    model_peer.gate = tmp_path / 'release-terminal'
    model_peer.replay_started = threading.Event()
    model_peer.release_reply = threading.Event()
    config = {'acp': {'durable_terminal_completions': True},
              'model': {'api_mode': 'chat_completions'}, 'approvals': {'mode': 'off'}}
    with gateway_owner(tmp_path, model_peer, config, boot='producer', crash=True) as producer:
        async with viewer(producer) as ws, editor(producer, tmp_path) as acp:
            owner, foreign = [(await ws.rpc('session.create', request_id=f'create-{name}', source='cli',
                                           cwd=str(tmp_path)))['session_id'] for name in ('owner', 'foreign')]
            await load(acp, tmp_path, owner, foreign)
            response = await acp.rpc('session/prompt', sessionId=owner,
                                     prompt=[{'type': 'text', 'text': 'start terminal'}])
            assert response.get('result', {}).get('stopReason') == 'end_turn', response
            await async_wait_until(lambda: replies(acp, 'READY_RESPONSE') == [owner], timeout=3,
                                   what='launching turn on ACP wire')
        model_peer.gate.touch()
        receipts = producer[0] / 'logs' / 'process-results'
        await async_wait_until(lambda: list(receipts.glob('proc_*.json')), timeout=8,
                               what='real terminal completion receipt before killing gateway')
        receipt: Path = next(receipts.glob('proc_*.json'))
        record = json.loads(receipt.read_text())
        assert 'TERMINAL_RESULT' in record['output'].splitlines() and record['exit_code'] == 0, record
        assert not any('REPLAY_RESPONSE' in json.dumps(r) for r in model_peer.requests)

    assert 'acp_completion_pending' in record
    seed_ineligible(receipt, record, foreign)
    with gateway_owner(tmp_path, model_peer, config, boot='replacement') as replacement:
        assert replacement[1]['instance_id'] != producer[1]['instance_id']
        async with editor(replacement, tmp_path) as acp:
            await load(acp, tmp_path, foreign, owner)
            await async_wait_until(model_peer.replay_started.is_set, timeout=8,
                                   what='replacement dispatching the retained terminal result')
            assert 'acp_completion_pending' in json.loads(receipt.read_bytes())
            model_peer.release_reply.set()
            try:
                await async_wait_until(lambda: replies(acp, 'REPLAY_RESPONSE'), timeout=8,
                                       what='gateway restart terminal replay on ACP wire')
            except AssertionError as exc:
                last_inputs = [str(next(m['content'] for m in reversed(r['messages']) if m['role'] == 'user'))[:350]
                               for r in model_peer.requests]
                raise AssertionError(f'{exc}; offline model inputs: {last_inputs}; ACP replies: '
                                     f'{replies(acp, "READY_RESPONSE")}') from exc
            assert replies(acp, 'REPLAY_RESPONSE') == [owner]
            await async_wait_until(lambda: 'acp_completion_pending' not in json.loads(receipt.read_bytes()),
                                   timeout=5, what='receipt ACK after the replacement turn')
            assert transcript_count(replacement[0], owner, 'user', receipt.stem) == 1
            assert transcript_count(replacement[0], owner, 'assistant', 'REPLAY_RESPONSE') == 1

    # Simulate losing only the receipt ACK, not rolling back the committed transcript.
    receipt.write_text(json.dumps(record))
    with gateway_owner(tmp_path, model_peer, config, boot='lost-ack') as restarted:
        async with editor(restarted, tmp_path) as acp:
            await load(acp, tmp_path, foreign, owner)
            await async_wait_until(lambda: 'acp_completion_pending' not in json.loads(receipt.read_bytes()),
                                   timeout=8, what='committed transcript settling lost ACK on restart')
            response = await acp.rpc('session/prompt', sessionId=owner,
                                     prompt=[{'type': 'text', 'text': 'barrier'}])
            assert response.get('result', {}).get('stopReason') == 'end_turn', response
            assert transcript_count(restarted[0], owner, 'assistant', 'REPLAY_RESPONSE') == 1
            assert sum('TERMINAL_RESULT' in next_user(request) for request in model_peer.requests) == 1

            # A subsequent opted-in live completion uses the same path once, without a raw fallback.
            response = await acp.rpc('session/prompt', sessionId=owner,
                                     prompt=[{'type': 'text', 'text': 'start terminal again'}])
            assert response.get('result', {}).get('stopReason') == 'end_turn', response
            await async_wait_until(
                lambda: transcript_count(restarted[0], owner, 'assistant', 'REPLAY_RESPONSE') == 2,
                timeout=8, what='next opted-in terminal completion delivered live')
    assert transcript_count(restarted[0], owner, 'user', receipt.stem) == 1
    assert transcript_count(restarted[0], owner, 'assistant', 'REPLAY_RESPONSE') == 2
    assert transcript_count(restarted[0], foreign, 'user', 'TERMINAL_RESULT') == 0
    assert sum('TERMINAL_RESULT' in next_user(request) for request in model_peer.requests) == 2
    for sid in (owner, foreign):
        assert transcript_count(restarted[0], sid, 'user', 'INELIGIBLE_RESULT') == 0


def next_user(request):
    return str(next(m['content'] for m in reversed(request['messages']) if m['role'] == 'user'))


def transcript_count(home, session, role, text):
    with sqlite3.connect((home / 'state.db').as_uri() + '?mode=ro', uri=True) as conn:
        return conn.execute('SELECT count(*) FROM messages WHERE session_id=? AND role=? AND instr(content,?)',
                            (session, role, text)).fetchone()[0]


def seed_ineligible(receipt, record, foreign):
    pending = record['acp_completion_pending']
    expired = time.time() - 8 * 24 * 60 * 60
    for name, changes in {
        'expired': {'started_at': expired - 1, 'acp_completion_pending': {**pending, 'finished_at': expired}},
        'foreign_parent': {'parent_session_id': foreign},
        'child': {'owner_task_id': 'sa-fixture'},
        'no_notify': {'notify_on_complete': False},
    }.items():
        path = receipt.with_name(f'proc_{name}.json')
        path.write_text(json.dumps({**record, 'id': path.stem, 'output': 'INELIGIBLE_RESULT', **changes}))
    receipt.with_name('proc_corrupt.json').write_text('{bad json')


@pytest.mark.platforms('posix')
@pytest.mark.asyncio
async def test_gateway_unset_preserves_legacy_receipt_and_delegation_replay(tmp_path, model_peer):
    model_peer.RequestHandlerClass = TerminalPeer
    model_peer.gate = tmp_path / 'release-terminal'
    model_peer.replay_started = threading.Event()
    model_peer.release_reply = threading.Event()
    config = {'model': {'api_mode': 'chat_completions'}, 'approvals': {'mode': 'off'}}
    with gateway_owner(tmp_path, model_peer, config, boot='producer', crash=True) as producer:
        async with viewer(producer) as ws, editor(producer, tmp_path) as acp:
            owner = (await ws.rpc('session.create', request_id='create-owner', source='cli',
                                  cwd=str(tmp_path)))['session_id']
            await load(acp, tmp_path, owner)
            response = await acp.rpc('session/prompt', sessionId=owner,
                                     prompt=[{'type': 'text', 'text': 'start terminal'}])
            assert response.get('result', {}).get('stopReason') == 'end_turn', response
            model_peer.release_reply.set()
            model_peer.gate.touch()
            receipts = producer[0] / 'logs' / 'process-results'
            await async_wait_until(lambda: list(receipts.glob('proc_*.json')), timeout=8,
                                   what='legacy result receipt')
            receipt = next(receipts.glob('proc_*.json'))
            raw = receipt.read_bytes()
            record = json.loads(raw)
            assert record['output'].splitlines()[0] == 'TERMINAL_RESULT'
            assert raw == json.dumps({
                'id': receipt.stem, 'command': record['command'], 'cwd': record['cwd'],
                'task_id': record['task_id'], 'owner_task_id': record['owner_task_id'],
                'session_key': record['session_key'], 'parent_session_id': owner,
                'started_at': record['started_at'], 'exit_code': 0, 'completion_reason': 'exited',
                'termination_source': '', 'notify_on_complete': True, 'output': record['output'],
            }, indent=2, ensure_ascii=False).encode()
            await async_wait_until(lambda: replies(acp, 'REPLAY_RESPONSE') == [owner], timeout=8,
                                   what='legacy live terminal delivery on ACP wire')
    result = await asyncio.to_thread(subprocess.run, [sys.executable, '-c', '''
import sys
from tools.async_delegation import dispatch_async_delegation, get_durable_delegation
from tests.waiting import wait_until
route, owner = sys.argv[1:]
handle = dispatch_async_delegation(goal='fixture', context=None, toolsets=None, role='general', model=None,
    session_key=route, parent_session_id=owner,
    runner=lambda: {'status': 'completed', 'summary': 'DELEGATION_RESTART_MARKER'})
wait_until(lambda: get_durable_delegation(handle['delegation_id'])['state'] == 'completed')
''', record['session_key'], owner], env=producer[2], cwd=producer[3],
                                     capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    with gateway_owner(tmp_path, model_peer, config, boot='replacement') as replacement:
        await async_wait_until(lambda: transcript_count(replacement[0], owner, 'user', 'DELEGATION_RESTART_MARKER'),
                               timeout=12, what='legacy delegation replay into its owner transcript')
    assert receipt.read_bytes() == raw
    assert transcript_count(replacement[0], owner, 'assistant', 'REPLAY_RESPONSE') == 1
    assert sum('TERMINAL_RESULT' in next_user(request) for request in model_peer.requests) == 1
