"""Opted-in terminal receipts are offered only to their exact gateway-local owner."""
import asyncio
from contextlib import contextmanager
import json
import logging
from pathlib import Path

from gateway.config import Platform
from gateway.session_authorities import active_authority
from tools.process_registry_notifications import format_process_notification
from tools.process_registry_results import (
    GATEWAY_TERMINAL_OWNER,
    acp_terminal_completions_enabled,
    pending_acp_completion,
    settle_acp_completion,
)

logger = logging.getLogger(__name__)


@contextmanager
def durable_terminal_owner(route, parent):
    token = GATEWAY_TERMINAL_OWNER.set((route, parent) if acp_terminal_completions_enabled() else None)
    try:
        yield
    finally:
        GATEWAY_TERMINAL_OWNER.reset(token)


def _owner_entry(authority, route, parent):
    entry = authority.runner.session_store.lookup_by_session_key(route) if authority else None
    if not entry or entry.suspended or not entry.origin or entry.origin.platform != Platform.LOCAL:
        return None
    if owns_terminal_receipt(authority, entry.origin.chat_id, entry.session_id, parent):
        return entry
    return None


def owns_terminal_receipt(authority, owner, target, parent):
    """On a local route only its original conversation or compression continuation can adopt."""
    return (authority.logical_owner(parent) == owner
            and (parent == target or authority.db.get_compression_tip(parent) == target))


def _ack_transcript(authority, row):
    descriptor = row['payload']['local_automation_v1']
    parent, route = descriptor['terminal_receipt_parent'], descriptor['route']
    kind, process_id, started_at = json.loads(row['request_id'])
    if kind != 'completion' or not _owner_entry(authority, route, parent):
        return
    # A committed FIFO row can precede transcript writes. Match the exact producer
    # input ID carried by restore_local_automation, including through compression.
    if any(authority.db.has_platform_message_id(sid, row['request_id'])
           for sid in authority.db.get_compression_chain(parent)):
        settle_acp_completion(process_id, route, started_at, parent=parent)


async def acknowledge_terminal(authority, row):
    try:
        await asyncio.to_thread(_ack_transcript, authority, row)
    except (OSError, RuntimeError):
        logger.warning('Could not acknowledge gateway terminal result %s', row['request_id'], exc_info=True)


async def offer_terminal(runner, event) -> bool | None:
    """Both live and replay offers use identical redacted bytes and the same FIFO identity."""
    from gateway.session_automation import completion_admission
    from tools.process_registry_notifications import should_surface_notification

    if not acp_terminal_completions_enabled():
        return
    authority = active_authority(runner)
    parent, route = event['parent_session_id'], event['session_key']
    if not await asyncio.to_thread(_owner_entry, authority, route, parent):
        return
    pending = await asyncio.to_thread(pending_acp_completion, event['session_id'], route,
                                      event['started_at'], parent=parent)
    if not pending:
        return
    pending.update(parent_session_id=parent, terminal_receipt_parent=parent)
    if row := await asyncio.to_thread(completion_admission, runner, pending):
        if row['payload'].get('local_automation_v1', {}).get('terminal_receipt_parent') == parent:
            await acknowledge_terminal(authority, row)
        return  # Existing native claims own recovery, including indeterminate started claims.
    if not should_surface_notification(pending):
        return
    if text := format_process_notification(pending):
        return await runner._deliver_completion_notification_scoped(text, pending)
    return None


async def replay_terminal_completions(runner):
    """Restore each serving authority's own receipts after its native routes are recovered."""
    from gateway.run import _async_profile_runtime_scope
    from tools.process_registry import process_registry

    for authority in runner.session_authorities.serving():
        async with _async_profile_runtime_scope(Path(authority.profile_id)):
            if acp_terminal_completions_enabled():
                for event in await asyncio.to_thread(process_registry.restore_gateway_completions):
                    await offer_terminal(runner, event)
