"""Synchronous recall shares one finite deadline across host wait and client attempts."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import hindsight_hermes as plugin
import pytest
from conftest import FakeClient


@pytest.mark.parametrize("sync_prefetch", [False, True])
@pytest.mark.parametrize("close_fails", [False, True])
def test_reconnect_retries_once_and_keeps_a_failed_close_owned(provider, monkeypatch, sync_prefetch, close_fails):
    p, _ = provider({"recall_sync": sync_prefetch, "timeout": 120})
    p._mode = "local_embedded"
    calls = []

    class Stale:
        close_attempts = 0

        async def arecall(self, **kwargs):
            calls.append("stale:recall")
            raise ConnectionError("connection refused")

        async def aclose(self):
            self.close_attempts += 1
            calls.append("stale:close")
            if close_fails and self.close_attempts == 1:
                raise RuntimeError("close failed")

    class Replacement:
        async def arecall(self, **kwargs):
            calls.append("replacement:recall")
            return SimpleNamespace(results=[SimpleNamespace(text="replacement fact", scores=None)])

        async def aclose(self):
            calls.append("replacement:close")

    stale = p._client = Stale()
    monkeypatch.setattr(p, "_new_embedded_client", Replacement)
    try:
        result = (
            p.prefetch("current work")
            if sync_prefetch
            else p.handle_tool_call("hindsight_recall", {"query": "current work"})
        )
        # A failed close does not make recall unusable while budget remains.
        assert "replacement fact" in result
        assert calls == ["stale:recall", "stale:close", "replacement:recall"]
        assert (stale in p._retiring) is close_fails
    finally:
        p.shutdown()
    # Shutdown closes the replacement and, after a failed close, the still-owned stale client.
    assert calls[3:] == ["replacement:close", *(["stale:close"] if close_fails else [])]


@pytest.mark.parametrize("expiry_boundary", ["lock_release", "close_scheduling"])
def test_expired_reconnect_keeps_stale_client_owned_until_closed(provider, monkeypatch, expiry_boundary):
    p, _ = provider({"recall_sync": True, "timeout": 120})
    clock = Mock(monotonic=Mock(return_value=10.0))
    monkeypatch.setattr(plugin, "time", clock)
    p._mode = "local_embedded"
    calls = []

    class Client:
        async def arecall(self, **kwargs):
            calls.append("recall")
            raise ConnectionError("connection refused")

        def aclose(self):
            if expiry_boundary == "close_scheduling":
                clock.monotonic.return_value = 21.0

            async def close():
                calls.append("close")

            return close()

    client = p._client = Client()
    lock = threading.Lock()

    class ExpireAfterDetach:
        def acquire(self, *args, **kwargs):
            return lock.acquire(*args, **kwargs)

        def release(self):
            if p._client is None:
                clock.monotonic.return_value = 21.0
            lock.release()

    p._client_lock = ExpireAfterDetach()
    factory = Mock(side_effect=AssertionError("post-deadline reconnect invoked"))
    monkeypatch.setattr(p, "_new_embedded_client", factory)
    try:
        assert p.prefetch("current work", deadline=20.0) == ""
        assert calls.count("recall") == 1
        factory.assert_not_called()
        # An unscheduled close must leave a shutdown-visible owner, not a lost local.
        assert "close" in calls or client in p._retiring
        assert p._client is None
        p.shutdown()
        assert calls == ["recall", "close"]
    finally:
        p.shutdown()


def test_sync_advertises_configured_budget_but_async_does_not(provider):
    p, _ = provider({"recall_sync": True, "timeout": 37})
    try:
        assert p.prefetch_timeout == 37
        p._recall_sync = False
        assert p.prefetch_timeout is None
    finally:
        p.shutdown()


def test_expired_prefetch_does_not_dispatch_an_operation(provider):
    p, client = provider({"recall_sync": True, "timeout": 120})
    try:
        assert p.prefetch("current work", deadline=plugin.time.monotonic() - 1) == ""
        assert client.recalls == []
        assert p.recall_status() is None
    finally:
        p.shutdown()


def test_timeout_cancels_only_prefetch_coroutine(provider, monkeypatch):
    p, _ = provider({"recall_sync": True, "timeout": 120})
    cancelled = threading.Event()
    started = threading.Event()

    class Client:
        async def arecall(self, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async def aclose(self):
            pass

    p._client = Client()
    try:
        assert p.prefetch("current work", deadline=plugin.time.monotonic() + 0.1) == ""
        assert started.is_set()
        assert cancelled.wait(5), "timed-out prefetch must cancel its local async work"
        assert p.recall_status() is None
        # No prefetch deadline escapes the invocation into unrelated tools/retains.
        scheduled = Mock(return_value="outside-prefetch")
        monkeypatch.setattr(plugin, "_run_sync", scheduled)
        coro = asyncio.sleep(0)
        try:
            assert p._run_sync(coro) == "outside-prefetch"
            scheduled.assert_called_once_with(coro, timeout=120)
        finally:
            coro.close()
    finally:
        p.shutdown()


def test_shared_deadline_prevents_client_creation_after_expiry(provider, monkeypatch):
    p, _ = provider({"recall_sync": True, "timeout": 120})
    p._client = None
    factory = Mock(side_effect=AssertionError("expired client factory invoked"))
    monkeypatch.setattr(p, "_new_cloud_client", factory)
    try:
        assert p.prefetch("current work", deadline=plugin.time.monotonic() - 1) == ""
        factory.assert_not_called()
    finally:
        p.shutdown()


def test_embedded_close_exhausts_same_deadline_without_retry_factory(provider, monkeypatch):
    p, _ = provider({"recall_sync": True, "timeout": 120})
    clock = Mock(monotonic=Mock(return_value=10.0))
    monkeypatch.setattr(plugin, "time", clock)
    p._mode = "local_embedded"
    calls = []

    class Client:
        async def arecall(self, **kwargs):
            calls.append("recall")
            raise ConnectionError("connection refused")

        async def aclose(self):
            calls.append("close")
            clock.monotonic.return_value = 20.0

    p._client = Client()
    factory = Mock(side_effect=AssertionError("expired reconnect factory invoked"))
    monkeypatch.setattr(p, "_new_embedded_client", factory)
    try:
        assert p.prefetch("current work", deadline=20.0) == ""
        assert calls == ["recall", "close"]
        factory.assert_not_called()
    finally:
        p.shutdown()


class _CloseWitness:
    """A pooled connection whose transport-close notification the test releases."""

    transport = None

    def __init__(self, closed: asyncio.Future):
        self.closed = closed
        self.close_started = threading.Event()

    def close(self):
        self.close_started.set()


@pytest.mark.parametrize("resists_cancel", [False, True])
def test_cancelled_sdk_close_neither_poisons_later_calls_nor_blocks_tools(provider, monkeypatch, resists_cancel):
    """Real SDK close chain (Hindsight → ApiClient → RESTClientObject → aiohttp), cut by the deadline.

    aiohttp marks the session closed before awaiting transport closure, so a client whose close
    was cancelled is unusable. Later prefetch and tool calls must get a replacement; a close that
    resists cancellation keeps its prefetch worker unsettled without holding tools hostage.
    """
    import socket

    from hindsight_client import Hindsight

    def offline(*args, **kwargs):
        raise AssertionError("network prohibited")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)

    p, _ = provider({"recall_sync": True, "timeout": 120})
    p._mode = "local_embedded"
    cancel_attempted = threading.Event()

    class ResistantFuture(asyncio.Future):
        def cancel(self, msg=None):
            cancel_attempted.set()
            return False

    class Stale(Hindsight):
        recalls = closes = 0
        witness = None

        async def arecall(self, **kwargs):
            self.recalls += 1
            if self.recalls > 1:
                return await super().arecall(**kwargs)
            # Hold a pooled connection as an in-flight request would, then lose the daemon.
            rest = self._api_client.rest_client
            rest._ensure_session()
            loop = asyncio.get_running_loop()
            self.witness = _CloseWitness(ResistantFuture(loop=loop) if resists_cancel else loop.create_future())
            rest._pool_manager.connector._acquired.add(self.witness)
            raise ConnectionError("connection refused")

        async def aclose(self):
            self.closes += 1
            await super().aclose()

    stale = p._client = Stale("http://offline.invalid", api_key=None, max_attempts=1)
    built_by = []

    def replacement():
        built_by.append(threading.current_thread().name)
        return FakeClient(recall_texts=["replacement fact"])

    monkeypatch.setattr(p, "_new_embedded_client", replacement)
    first: list[str] = []
    expired = threading.Thread(
        target=lambda: first.append(p.prefetch("first work", deadline=plugin.time.monotonic() + 0.3)),
        name="expired-prefetch",
    )
    tool_result: list[str] = []
    tool = threading.Thread(
        target=lambda: tool_result.append(p.handle_tool_call("hindsight_recall", {"query": "tool work"})),
        name="ordinary-tool",
    )
    try:
        expired.start()
        if resists_cancel:
            assert cancel_attempted.wait(5), "deadline did not try to cancel the close"
            assert stale.witness.close_started.is_set()
            # Cleanup is still unsettled, so its worker stays out (the host counts it as stuck)...
            assert expired.is_alive()
            # ...while an ordinary tool gets a usable client within a bounded time.
            tool.start()
            tool.join(2)
            assert not tool.is_alive(), "ordinary tool blocked behind unsettled cleanup"
            assert expired.is_alive(), "cleanup reported settled before its close finished"
        else:
            expired.join(5)
            assert not expired.is_alive()
            assert stale.witness.close_started.is_set()
            assert stale._api_client.rest_client._pool_manager.closed
            assert built_by == [], "expired invocation built a replacement"
            assert "replacement fact" in p.prefetch("next work")
            tool.start()
            tool.join(5)
        assert "replacement fact" in tool_result[0]
        assert built_by == ["ordinary-tool" if resists_cancel else "MainThread"]
    finally:
        if stale.witness is not None:
            plugin._get_loop().call_soon_threadsafe(
                lambda: stale.witness.closed.done() or stale.witness.closed.set_result(None)
            )
        expired.join(5)
        if tool.ident is not None:
            tool.join(5)
        assert not expired.is_alive() and not tool.is_alive()
    assert first == [""]
    assert stale.recalls == 1 and stale.closes == 1
    p.shutdown()
    # Its close was cancelled, so the withdrawn client stayed owned and shutdown closes it.
    assert stale.closes == 2
