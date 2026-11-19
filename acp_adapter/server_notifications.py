"""Deliver detached results through the ACP owner, never the gateway's separate queue."""

from __future__ import annotations

import asyncio
import contextlib
import logging

from acp.schema import TextContentBlock

logger = logging.getLogger(__name__)


class DelegationNotificationsMixin:
    def _start_completion_consumer(self) -> None:
        if self._completion_task is not None and not self._completion_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Some embedders connect before entering the loop; initialize starts it there.
            return
        self._completion_task = loop.create_task(self._watch_delegation_completions())

    async def aclose(self) -> None:
        """Join the connection's consumer before the stdio owner's sessions end."""
        if self._completion_task is not None:
            self._completion_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._completion_task
            self._completion_task = None

    async def _watch_delegation_completions(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            for state in self.session_manager.loaded_sessions():
                with state.runtime_lock:
                    busy = state.is_running or state.command_op
                if busy or self._conn is None:
                    continue
                try:
                    await self._drain_delegation_completions(state)
                except Exception:
                    logger.exception("Could not deliver ACP delegation result to %s", state.session_id)

    async def _drain_delegation_completions(self, state) -> None:
        from tools.process_registry import process_registry

        def owns(event):
            if event.get("type") == "completion":
                # Terminal background processes: same ownership proof the registry
                # router applies to ordinary events — plain session-key equality.
                # Child-process suppression and poll-observed skips stay in the drain.
                return bool(event.get("session_key")) and event.get("session_key") == state.session_id
            return (
                event.get("type") == "async_delegation"
                and bool(event.get("delegation_id"))
                and event.get("session_key") == state.session_id
                and event.get("origin_ui_session_id", "") in ("", state.session_id)
            )

        def drain_for_owner():
            from tools.process_registry_notifications import format_process_notification, should_surface_notification

            batch = process_registry.drain_notifications(owns_event=owns)
            if self._durable_terminal_completions and state.session_id not in self._terminal_replay_scanned:
                for event in process_registry.restore_acp_completions(state.session_id):
                    if should_surface_notification(event):
                        batch.append((event, format_process_notification(event)))
                self._terminal_replay_scanned.add(state.session_id)
            return batch

        drain = asyncio.create_task(asyncio.to_thread(drain_for_owner))
        try:
            batch = await asyncio.shield(drain)
        except asyncio.CancelledError:
            # The executor still owns the pop; recover its result before closing.
            for event, _ in await drain:
                process_registry.completion_queue.put(event)
            raise
        for index, (event, text) in enumerate(batch):
            if event.get("type") == "completion" and not (
                event.get("session_key") or event.get("origin_ui_session_id")
            ):
                # The registry admits unaddressed legacy records for single-session
                # consumers. ACP cannot attribute one to any loaded conversation.
                logger.warning("Dropping ownerless ACP terminal completion: process_id=%s",
                               event.get("session_id", ""))
                continue
            try:
                await self._deliver_delegation_completion(state, event, text)
            except BaseException:
                # Cancellation must not strand the rest of an already-drained batch.
                for remaining, _ in batch[index + 1:]:
                    process_registry.completion_queue.put(remaining)
                raise

    async def _deliver_delegation_completion(self, state, event: dict, text: str) -> None:
        from tools.async_delegation import (
            claim_event_delivery, complete_event_delivery, defer_completion_delivery, release_completion_delivery,
        )
        from tools.process_registry import process_registry

        claim, accepted, attempted = None, False, False
        prompt_task = None
        durable_terminal = None
        try:
            if self._durable_terminal_completions and event.get("type") == "completion":
                from tools.process_registry_notifications import format_process_notification
                from tools.process_registry_results import pending_acp_completion, settle_acp_completion

                identity = (event.get("session_id", ""), state.session_id, event.get("started_at"))
                durable_terminal = await asyncio.to_thread(pending_acp_completion, *identity)
                if durable_terminal:
                    # Use the same forced-redacted text on live admission and
                    # restart so a crash after transcript commit cannot repeat the turn.
                    text = format_process_notification(durable_terminal)
                elif event.get("acp_pending"):
                    accepted = True  # Expired, suppressed, settled or invalid since the scan.
                    return
            claiming = asyncio.create_task(asyncio.to_thread(claim_event_delivery, event, "acp"))
            try:
                claim = await asyncio.shield(claiming)
            except asyncio.CancelledError:
                claim = await claiming
                raise
            if claim is None:
                # A duplicate whose durable result is already claimed or delivered.
                accepted = True
                return
            # If the editor disconnected after persistence, a retry settles the existing
            # admission rather than running the same completion through the model twice.
            recorded = await asyncio.to_thread(
                self.session_manager.has_persisted_user_message, state, text,
            )
            if not recorded:
                prompt_task = asyncio.create_task(self.prompt(
                    prompt=[TextContentBlock(type="text", text=text)], session_id=state.session_id,
                    _background_notice=True,
                ))
                recorded = await self._wait_for_completion_admission(state, text, prompt_task)
            if recorded:
                # The result-handling turn can inspect its own receipt. Waiting until
                # its reply finishes makes that turn wait on its own acknowledgement.
                if durable_terminal:
                    await asyncio.to_thread(settle_acp_completion, *identity)
                else:
                    await asyncio.to_thread(complete_event_delivery, event, claim)
                accepted = True
            if prompt_task is not None:
                response = await prompt_task
                attempted = not recorded and response.stop_reason != "refusal"
        finally:
            if prompt_task is not None:
                if not prompt_task.done():
                    prompt_task.cancel()
                await asyncio.gather(prompt_task, return_exceptions=True)
            if not accepted:
                # Busy/uncertain admission refunds its attempt; an actual failed model
                # turn spends the normal bounded budget, with the result still queryable.
                process_registry.completion_queue.put(event)
                if claim:
                    release = release_completion_delivery if attempted else defer_completion_delivery
                    await asyncio.to_thread(release, event["delegation_id"], claim)

    async def _wait_for_completion_admission(self, state, text: str, prompt_task: asyncio.Task) -> bool:
        while not prompt_task.done():
            if await asyncio.to_thread(self.session_manager.has_persisted_user_message, state, text):
                return True
            await asyncio.wait({prompt_task}, timeout=0.1)
        return await asyncio.to_thread(self.session_manager.has_persisted_user_message, state, text)
