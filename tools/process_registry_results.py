"""Bounded, profile-local receipts for completed terminal processes.

Receipts are read through process_manage and never adopted as live PIDs.
Only explicitly opted-in ACP and gateway-local receipts carry a pending notification. Each producer writes its own file so independent one-shot
parents cannot overwrite each other's results in the running-PID checkpoint.
"""

import json
import logging
import re
import sqlite3
import time
from contextvars import ContextVar
from typing import TYPE_CHECKING

from hermes_dir_acl import make_user_dir

from hermes_constants import get_hermes_home
from utils import atomic_json_write

if TYPE_CHECKING:
    from tools.process_registry import ProcessSession

logger = logging.getLogger("tools.process_registry")

RESULT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_RETAINED_RESULTS = 64
ACP_TERMINAL_OWNER = ContextVar("acp_terminal_owner", default="")
GATEWAY_TERMINAL_OWNER: ContextVar[tuple[str, str] | None] = ContextVar("gateway_terminal_owner", default=None)
_PENDING = "acp_completion_pending"
_RESULT_FIELDS = (
    "id", "command", "cwd", "task_id", "owner_task_id", "session_key",
    "parent_session_id", "started_at", "exit_code", "completion_reason",
    "termination_source", "notify_on_complete",
)


class ProcessResultMixin:
    def _move_to_finished(self, session: "ProcessSession") -> bool:
        """Move a session from running to finished.
        Idempotent: kill_process() and the reader thread can both call this; only
        the FIRST move enqueues the completion notification, so no duplicates.
        Returns True when this call is the one that persisted the session."""
        from tools.process_registry import save_completed_result

        with self._lock:
            was_running = session.id in self._running
            if was_running:
                session._finish_claimed = True
                session.exited_at = time.time()
                # Keep the session tracked until its result is durable. A finite
                # parent must not observe completion and exit during this write.
                if session.durable_acp_completion or session.durable_gateway_completion:
                    save_completed_result(session, acp_pending=(
                        session.notify_on_complete and not self._drain_should_skip(session.id)
                    ))
                else:
                    save_completed_result(session)
                self._running.pop(session.id)
            self._finished[session.id] = session
        # Release the retained Popen/PTY handles now: otherwise every
        # finished-but-unpruned session keeps its stdout pipe (or PTY master)
        # FD open until FINISHED_TTL_SECONDS elapses, and heavy background
        # churn can exhaust the gateway's FD limit. On the reader-thread path
        # the pipe is already at EOF; on the kill/reconcile paths the reader
        # may still be draining — its next read raises on the closed stream
        # and the loop exits, dropping at most the unread tail of a process
        # that was just killed. poll()/wait()/read_log() serve from the
        # buffered ``output_buffer``, never from the pipe.
        try:
            self._publish_finished(session, was_running)
        finally:
            # The owner releases waiters only after its notice is queued (or its publish
            # failed, so a waiter never parks forever). A duplicate leaves the event to it.
            if was_running or not session._finish_claimed:
                session._completion_event.set()
        return was_running

    def _publish_finished(self, session: "ProcessSession", was_running: bool) -> None:
        from tools.process_registry import _completion_output, _redact_process_result

        self._release_finished_handles(session)
        self._write_checkpoint()
        if was_running and session.notify_on_complete:
            notification = {
                "type": "completion",
                "session_id": session.id,
                "session_key": session.session_key,
                "task_id": session.task_id,
                "owner_task_id": session.owner_task_id,
                "command": session.command,
                **({"handoff_note": session.handoff_note} if session.handoff_note else {}),
                **self._exit_fields(session),
                # A consumer that relays the output (a bot DM's reply) must know it is not whole.
                **_completion_output(session),
                # Stable producer identity across checkpoint recovery (unlike a
                # consumer-observed completion timestamp).
                "started_at": session.started_at,
            }
            _redact_process_result(notification)
            self.completion_queue.put(notification)


def _result_paths():
    """Prune by completion time, not start time (jobs can take days)."""
    directory = get_hermes_home() / "logs" / "process-results"
    cutoff = time.time() - RESULT_RETENTION_SECONDS
    retained = []
    for path in directory.glob("proc_*.json"):
        try:
            modified = path.stat().st_mtime
            if modified < cutoff:
                path.unlink(missing_ok=True)
            else:
                retained.append((modified, path))
        except FileNotFoundError:
            continue  # Another producer pruned it.
    retained.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    for _, path in retained[MAX_RETAINED_RESULTS:]:
        path.unlink(missing_ok=True)
    return [path for _, path in retained[:MAX_RETAINED_RESULTS]]


def acp_terminal_completions_enabled() -> bool:
    from hermes_cli.config import read_raw_config

    try:
        acp = read_raw_config().get("acp")
        return isinstance(acp, dict) and acp.get("durable_terminal_completions") is True
    except (OSError, RuntimeError, ValueError):
        logger.warning("Could not read ACP durable terminal configuration", exc_info=True)
        return False


def save_completed_result(session, *, acp_pending: bool = False) -> None:
    from agent.redact import redact_sensitive_text, redact_terminal_output
    from tools.process_registry import COMPLETION_OUTPUT_CHARS, MAX_OUTPUT_CHARS

    with session._lock:
        record = {key: getattr(session, key) for key in _RESULT_FIELDS}
        record["output"] = session.output_buffer[-MAX_OUTPUT_CHARS:]
    # Live-output opt-out must not persist raw credentials in durable receipts.
    record["output"] = redact_terminal_output(record["output"], record["command"], force=True)
    record["command"] = redact_sensitive_text(record["command"], code_file=True, force=True)
    directory = get_hermes_home() / "logs" / "process-results"
    try:
        from hermes_constants import assert_named_profile_home_live
        assert_named_profile_home_live(directory)
        make_user_dir(directory, mode=0o700, parents=True, exist_ok=True)
        path = directory / f"{session.id}.json"
        if session.durable_acp_completion or session.durable_gateway_completion:
            from hermes_cli.active_sessions import _FileLock

            with _FileLock(directory / ".acp-completions.lock"):
                # A kill racing the reader may rewrite the result. Preserve its
                # pending/settled disposition, but never recreate a settled offer.
                previous = _read_result(path)
                if previous and previous.get("started_at") == session.started_at:
                    if _PENDING in previous:
                        record[_PENDING] = previous[_PENDING]
                elif acp_pending and not (record["owner_task_id"] or record["task_id"]).startswith("sa-"):
                    record[_PENDING] = {
                        "finished_at": session.exited_at,
                        "output_limit": session.completion_output_chars or COMPLETION_OUTPUT_CHARS,
                        "handoff_note": redact_sensitive_text(session.handoff_note, force=True),
                    }
                    if session.durable_gateway_completion:
                        record[_PENDING]["gateway"] = True
                atomic_json_write(path, record, mode=0o600)
        else:
            atomic_json_write(path, record, mode=0o600)
        _result_paths()
    except (OSError, RuntimeError):
        # Preserve live delivery on disk failure, but never silently claim durability.
        logger.warning("Could not retain completed process result %s", session.id, exc_info=True)


def _read_result(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


def _pending_event(record, process_id, *, gateway=False):
    if not record or not re.fullmatch(r"proc_[\w]+", process_id) or record.get("id") != process_id:
        return None
    owner = record.get("session_key")
    pending = record.get(_PENDING)
    if not isinstance(pending, dict) or pending.get("gateway", False) is not gateway:
        return None
    started, finished = record.get("started_at"), pending.get("finished_at")
    output_limit = pending.get("output_limit")
    note = pending.get("handoff_note")
    now = time.time()
    parent = record.get("parent_session_id")
    if (not isinstance(owner, str) or not owner or not isinstance(parent, str) or not parent
            or (not gateway and owner != parent)
            or record.get("notify_on_complete") is not True
            or any(type(t) not in (int, float) for t in (started, finished))
            or not 0 < started <= finished <= now or now - finished >= RESULT_RETENTION_SECONDS
            or type(output_limit) is not int or output_limit <= 0 or not isinstance(note, str)
            or type(record.get("exit_code")) is not int
            or not all(isinstance(record.get(k), str) for k in (
                "command", "output", "task_id", "owner_task_id", "completion_reason", "termination_source",
            ))):
        return None
    if (record["owner_task_id"] or record["task_id"]).startswith("sa-"):
        return None
    output = record["output"]
    return {**{k: record[k] for k in (
        "session_key", "started_at", "task_id", "owner_task_id", "command", "exit_code",
        "completion_reason", "termination_source",
    )}, "session_id": process_id, "type": "completion", "acp_pending": True,
        "handoff_note": note, "output": output[-output_limit:],
        "output_cut": max(0, len(output) - output_limit)}


def pending_acp_completions(owner: str | None, tracked: set[str], *, gateway=False) -> list[dict]:
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not scan ACP terminal completion receipts", exc_info=True)
        return []
    events = []
    for path in reversed(paths):
        if path.stem in tracked:
            continue
        record = _read_result(path)
        event = _pending_event(record, path.stem, gateway=gateway)
        if event and (owner is None or event["session_key"] == owner):
            if gateway:
                event.update(parent_session_id=record["parent_session_id"], gateway_pending=True)
            events.append(event)
    return events


def pending_acp_completion(process_id: str, owner: str, started_at: float, *, parent=None) -> dict | None:
    if not re.fullmatch(r"proc_[\w]+", process_id):
        return None
    path = get_hermes_home() / "logs" / "process-results" / f"{process_id}.json"
    record = _read_result(path)
    event = _pending_event(record, process_id, gateway=parent is not None)
    if (event and (event["session_key"], event["started_at"]) == (owner, started_at)
            and (parent is None or record["parent_session_id"] == parent)):
        return event
    return None


def settle_acp_completion(process_id: str, owner: str, started_at: float, *, parent=None) -> None:
    if not re.fullmatch(r"proc_[\w]+", process_id):
        return
    from hermes_cli.active_sessions import _FileLock
    from hermes_constants import assert_named_profile_home_live

    directory = get_hermes_home() / "logs" / "process-results"
    path = directory / f"{process_id}.json"
    if not path.is_file():
        return
    assert_named_profile_home_live(directory)
    with _FileLock(directory / ".acp-completions.lock"):
        record = _read_result(path)
        pending = record and record.get(_PENDING)
        if (isinstance(pending, dict) and record.get("id") == process_id
                and pending.get("gateway", False) is (parent is not None)
                and (parent is None or record.get("parent_session_id") == parent)
                and (record.get("session_key"), record.get("started_at")) == (owner, started_at)):
            del record[_PENDING]
            atomic_json_write(path, record, mode=0o600)


def _owns_result(owner: str, parent: str | None) -> bool:
    if not parent:
        return False
    if owner == parent:
        return True
    from hermes_state import SessionDB

    # Pure lineage read on the hot path of every retained-result load; a writable open here
    # was one more writer handle per call inside the gateway (#100896).
    db = SessionDB(read_only=True)
    try:
        return db.get_compression_tip(parent) == owner
    finally:
        db.close()


def load_completed_results(prefix: str = "") -> dict:
    """Restore read-only snapshots; no process handles, watchers, or queue events."""
    from tools.process_registry import ProcessSession

    from gateway.session_context import get_session_env

    owner = get_session_env("HERMES_SESSION_ID", "")
    if not owner:
        return {}
    results = {}
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not read retained process results", exc_info=True)
        return results
    for path in paths:
        if not path.stem.startswith(prefix):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["id"] != path.stem or not re.fullmatch(r"proc_[\w]+", record["id"]):
                continue
            if not _owns_result(owner, record.get("parent_session_id")):
                continue
            session = ProcessSession(
                **{key: record[key] for key in _RESULT_FIELDS},
                exited=True, output_buffer=record["output"], durable_acp_completion=_PENDING in record,
            )
            session._completion_event.set()
            results[session.id] = session
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            logger.debug("Skipping unreadable process result %s", path.name, exc_info=True)
    return results
