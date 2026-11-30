"""Payload-free Reflect correlation, independent of optional tracing exporters.

IDs are server-generated, not bank/time labels or caller-controlled headers.
Context variables follow asyncio child tasks (including wait_for and detached
cache cleanup) without changing task ownership or cancellation. A task_cancelled
observation means only that this await unwound, not that remote work stopped.
Client-side deadlines are invisible here unless an ASGI disconnect arrives.
success means a normal local return, not HTTP 200 or remote cancellation.
status is populated only for response_start; phase_id=none marks point events.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from typing import Literal, ParamSpec, TypeVar

from .cancellation import OperationCancelledError

logger = logging.getLogger(__name__)
_reflect_invocation: ContextVar[str | None] = ContextVar("reflect_diagnostic_id", default=None)

ReflectPhase = Literal["http", "engine", "agent", "retrieval", "llm", "provider", "cache_cleanup"]
ReflectState = Literal[
    "start",
    "success",
    "exception",
    "timeout",
    "operation_cancelled",
    "task_cancelled",
    "disconnect_observed",
    "cancel_requested",
    "response_start",
    "cache_cleanup_detached",
]
_P = ParamSpec("_P")
_R = TypeVar("_R")


def observe_reflect(
    phase: ReflectPhase, *, entry: bool = False
) -> Callable[[Callable[_P, Awaitable[_R]]], Callable[_P, Awaitable[_R]]]:
    """Observe existing async boundaries without changing their signatures."""

    def decorate(fn: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
        @wraps(fn)
        async def observed(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            with reflect_invocation() if entry else nullcontext(), reflect_phase(phase):
                return await fn(*args, **kwargs)

        return observed

    return decorate


@contextmanager
def reflect_invocation(*, new: bool = False) -> Iterator[None]:
    """HTTP ingress starts a new ID; engine entry reuses it. Always reset."""
    token = None
    if new or _reflect_invocation.get() is None:
        token = _reflect_invocation.set(uuid.uuid4().hex)
    try:
        yield
    finally:
        if token is not None:
            _reflect_invocation.reset(token)


def reflect_event(
    phase: ReflectPhase,
    state: ReflectState,
    *,
    phase_id: str = "none",
    elapsed_ms: int = 0,
    status: int = 0,
) -> None:
    """Only static labels, opaque IDs and numeric metadata enter this stream."""
    invocation_id = _reflect_invocation.get()
    if invocation_id is not None:
        logger.info(
            "REFLECT_DIAG id=%s phase=%s phase_id=%s state=%s elapsed_ms=%d status=%d",
            invocation_id,
            phase,
            phase_id,
            state,
            elapsed_ms,
            status,
        )


@contextmanager
def reflect_phase(phase: ReflectPhase) -> Iterator[None]:
    """Observe a local boundary; preserve return values and raised exceptions."""
    if _reflect_invocation.get() is None:
        yield
        return
    phase_id = uuid.uuid4().hex
    started = time.monotonic()
    state: ReflectState = "success"
    reflect_event(phase, "start", phase_id=phase_id)
    try:
        yield
    except OperationCancelledError:
        state = "operation_cancelled"
        raise
    except asyncio.CancelledError:
        state = "task_cancelled"
        raise
    except TimeoutError:
        state = "timeout"
        raise
    except BaseException:
        state = "exception"
        raise
    finally:
        reflect_event(phase, state, phase_id=phase_id, elapsed_ms=int((time.monotonic() - started) * 1000))
