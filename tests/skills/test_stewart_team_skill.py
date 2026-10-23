"""Phone handoff preserves requests and uses native attributed profile delivery."""
import importlib.util
import json
from pathlib import Path
import stat
import subprocess
import sys

import pytest


@pytest.fixture
def team(tmp_path, monkeypatch):
    root = tmp_path / '.hermes'
    target = root / 'profiles/researcher'
    target.mkdir(parents=True)
    (target / 'profile.yaml').write_text('description: Research\n')
    (root / '.env').write_text('OPENAI_API_KEY=source-only\n')
    (target / '.env').write_text('OPENAI_API_KEY=target-only\n')
    tasks = root / 'team/tasks/example'
    tasks.mkdir(parents=True)
    request = tasks / 'request-researcher.md'
    request.write_text('Read the assigned evidence. Literal shell text: $(never-run).\n')
    manifest = {'repository': str(tmp_path / 'repo'), 'profiles': [
        {'id':'default', 'home':str(root)}, {'id':'researcher', 'home':str(target)}]}
    (root / 'team/manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setenv('OPENAI_API_KEY', 'source-only')
    monkeypatch.setenv('HERMES_SESSION_ID', 'caller-session')
    path = Path(__file__).resolve().parents[2] / 'optional-skills/productivity/stewart-team/scripts/handoff.py'
    spec = importlib.util.spec_from_file_location('stewart_handoff', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'get_default_hermes_root', lambda: root)
    monkeypatch.setattr(module, 'get_hermes_home', lambda: root)
    return module, root, target, request


def test_phone_handoff_keeps_request_and_uses_native_delivery(team, monkeypatch):
    module, root, target, request = team
    original = request.read_bytes()
    calls = []

    def run(command, *, env, check):
        calls.append(command)
        assert Path(command[1]).name == 'bot_mode_dm.py'
        assert command[2] == '--run-delivery'
        author = json.loads(command[command.index('--author') + 1])
        assert author == {'id':'bot:default', 'name':'hermes', 'is_bot':True}
        assert command[command.index('--profile-home') + 1] == str(target)
        assert command[0] == sys.executable
        # Local delivery belongs only to the profile authority, never a CLI fallback.
        assert command[-2:] == ['--profile-home', str(target)]
        assert env['OPENAI_API_KEY'] == 'target-only'
        assert env.get('HERMES_SESSION_ID') != 'caller-session'
        temporary = Path(command[command.index('query-file') + 1])
        assert temporary != request
        assert original.decode().strip() in temporary.read_text()
        assert stat.S_IMODE(temporary.stat().st_mode) == 0o600
        assert check is False
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.main(['researcher', str(request)]) == 7
    assert len(calls) == 1
    assert request.read_bytes() == original


@pytest.mark.parametrize('case', ['unknown-target', 'outside-task', 'recursive-sender'])
def test_phone_handoff_refuses_unscoped_dispatch(team, monkeypatch, capsys, case):
    module, root, target, request = team
    role = 'researcher'
    if case == 'unknown-target':
        role = '../outside'
    elif case == 'outside-task':
        request = root / 'private.txt'
        request.write_text('not an assigned task')
    else:
        monkeypatch.setattr(module, 'get_hermes_home', lambda: target)

    def must_not_run(*args, **kwargs):
        pytest.fail('refused handoff started a process')

    monkeypatch.setattr(module.subprocess, 'run', must_not_run)
    with pytest.raises(SystemExit) as error:
        module.main([role, str(request)])
    assert error.value.code == 2
    assert 'error:' in capsys.readouterr().err
    assert not (root / 'cache/stewart-team').exists()
