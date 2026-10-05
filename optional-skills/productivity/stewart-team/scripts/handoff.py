"""Deliver a phone-chat assignment through Hermes's native Bot Mode transport."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from hermes_constants import get_default_hermes_root, get_hermes_home
from tools.bot_relay import BOT_CHAT_TURN_ARGS, delivery_env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    parser.add_argument('request', type=Path)
    args = parser.parse_args(argv)
    root = get_default_hermes_root().resolve()
    manifest = json.loads((root / 'team/manifest.json').read_text())
    profiles = {p['id']: p for p in manifest['profiles']}
    if args.target not in profiles:
        parser.error('target must be a profile from the installed team manifest')
    current = get_hermes_home().resolve()
    senders = [p for p in profiles.values() if Path(p['home']).resolve() == current]
    if len(senders) != 1:
        parser.error('caller is not an installed team profile')
    sender = senders[0]
    if sender['id'] != 'default':
        parser.error('phone handoffs are owned by the Chief of Staff')
    if args.target == sender['id']:
        parser.error('cannot hand off to the calling profile')
    request = args.request.resolve(strict=True)
    if not request.is_relative_to((root / 'team/tasks').resolve()):
        parser.error('request must be a saved file under the private team task directory')
    body = request.read_text().strip()
    if not body:
        parser.error('request is empty')
    target = Path(profiles[args.target]['home']).resolve()
    expected = (root / 'profiles' / args.target).resolve()
    if target != expected or not (target / 'profile.yaml').is_file():
        parser.error('target profile location or identity is invalid')
    repo = Path(manifest['repository'])
    author = {'id': 'bot:default', 'name': 'hermes', 'is_bot': True}
    content = (
        'Message from Chief of Staff (@hermes), an internal teammate. '
        'This is a bounded phone-chat handoff. Save the assigned result and return '
        'the substantive answer in your ordinary final response to this waiting '
        'transport. Do not send a separate message_agent reply or delegate onward. '
        'The assignment below conveys only the recorded user authorization.\n\n' + body
    )
    cache = root / 'cache/stewart-team'
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.md', dir=cache, delete=False) as f:
        f.write(content)
        temporary_request = f.name
    command = [str(repo / 'venv/bin/python'), str(repo / 'tools/bot_mode_dm.py'),
        '--run-delivery', '--author', json.dumps(author), 'query-file', temporary_request,
        '--profile-home', str(target), str(repo / 'venv/bin/hermes'), '-p', args.target,
        *BOT_CHAT_TURN_ARGS]
    # The native runner owns admission, target environment, locking and request cleanup.
    # Leave ambiguous delivery evidence in its care instead of deleting it on timeout.
    return subprocess.run(command, env=delivery_env(author, target), check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
