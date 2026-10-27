"""Gateway identity discovery must not open unrelated executables to resolve display aliases."""
import builtins
from pathlib import Path

import pytest

from gateway import status
from hermes_cli import gateway


@pytest.fixture
def profile_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    profile = home / "profiles" / "researcher"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    (profile / "gateway.parked").touch()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    wrappers = tmp_path / ".local" / "bin"
    wrappers.mkdir(parents=True)
    executable = wrappers / "unrelated-tool"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    real_open = builtins.open

    def guarded_open(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path) == executable:
            raise AssertionError("gateway inventory opened an unrelated executable")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    return home


def test_gateway_process_inventory_does_not_need_command_aliases(profile_home, monkeypatch):
    profile = profile_home / "profiles" / "researcher"
    monkeypatch.setattr(
        status, "get_running_pid_identity_strict",
        lambda path: (4321, 100.0) if path == profile / "gateway.pid" else None,
    )
    assert gateway.find_profile_gateway_processes(strict=True) == [
        gateway.ProfileGatewayProcess(profile="researcher", path=profile, pid=4321, create_time=100.0),
    ]


def test_launchd_label_inventory_does_not_need_command_aliases(profile_home):
    assert gateway.launchd_gateway_labels_for_install() == [
        "ai.hermes.gateway", "ai.hermes.gateway-researcher",
    ]
