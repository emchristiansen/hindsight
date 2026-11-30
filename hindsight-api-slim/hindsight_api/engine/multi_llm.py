"""Multi-LLM routing: failover, (weighted) round-robin and metadata across N providers.

``MultiLLMProvider`` wraps an ordered list of :class:`LLMProvider` members and a
:class:`~hindsight_api.config.LLMStrategyConfig`, exposing the same public surface
as a single ``LLMProvider`` so it drops into every existing call path (including
``with_config()`` / ``ConfiguredLLMProvider``).

Member 0 is the **primary** (the operation's unindexed/base LLM); members 1..N are
the indexed extras (``HINDSIGHT_API_<OP>LLM_<n>_*``). Each member keeps its own
internal retry budget, so we only advance to the next member after a member has
exhausted its retries and raised. A member refused for a rate limit with a time the
provider stated is skipped by later requests until then (see ``_MemberAvailability``).

Strategies:
- ``failover``: try members in declared order ``[0..N]``.
- ``round-robin``: rotate the starting member per request (optionally weighted),
  then fall through the remaining members on error.
- ``metadata``: retain only. Each retained item picks its member from its own
  ``metadata`` (see ``member_for_metadata``); an item matching no route uses the
  primary. Selection happens per item at fact-extraction time, so nothing about
  it is stored and no other operation is affected — see ``config.py`` and the
  configuration docs for what this does and does not promise.

Batch retain runs on the **first batch-capable member** in declared order (see
``batch_provider_impl``), which need not be the primary; once selected, the whole
batch lifecycle stays on that member and does not fail over. Every other direct
``_provider_impl`` access still resolves to the primary via attribute passthrough
— failover/round-robin apply to the interactive ``call`` / ``call_with_tools``
paths.
"""

import logging
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any

from ..config import LLM_STRATEGY_FAILOVER, LLM_STRATEGY_METADATA, LLMStrategyConfig, get_config
from .llm_interface import ProviderRateLimitResetError
from .llm_wrapper import LLMProvider, OutputTooLongError
from .remote_retry import status_code_of

if TYPE_CHECKING:
    from .llm_interface import LLMInterface
    from .llm_wrapper import ConfiguredLLMProvider, LLMToolCallResult

logger = logging.getLogger(__name__)


def _should_failover(exc: BaseException) -> bool:
    """Whether ``exc`` from one member should trigger a try on the next member.

    Generic ``Exception`` instances (network errors, provider 5xx, timeouts after
    a member's own retries) fail over. ``OutputTooLongError`` is propagated — a
    different provider won't fit an over-length output either. ``CancelledError``,
    ``KeyboardInterrupt`` and ``SystemExit`` are ``BaseException`` (not
    ``Exception``) and therefore propagate unchanged.
    """
    if isinstance(exc, OutputTooLongError):
        return False
    return isinstance(exc, Exception)


def _retry_after_at(headers: Mapping[str, str] | None, received: datetime) -> datetime | None:
    """When a plain 429's ``Retry-After`` says the member may answer again, or None.

    RFC 9110 §10.2.3 gives two forms, both honoured: delay-seconds (``1*DIGIT``),
    counted from ``received``, when the response arrived; and an HTTP-date, where a
    date before ``received`` means then. Anything else is None:
    an absent or empty header, a signed, fractional or exponent number, ``inf`` or
    ``nan``, an unparseable date, or a moment too far away to represent. The caller
    then uses the worker's ordinary backoff.
    """
    raw = headers.get("Retry-After") if headers else None
    if not isinstance(raw, str) or not (raw := raw.strip()):
        return None
    try:
        if raw.isascii() and raw.isdigit():
            return received + timedelta(seconds=int(raw))
        when = parsedate_to_datetime(raw)
        if when.tzinfo is None:  # an HTTP-date is always GMT
            when = when.replace(tzinfo=UTC)
        return max(when.astimezone(UTC), received)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _response_headers(exc: Exception) -> Mapping[str, str] | None:
    """The refusing response's headers, wherever the provider's error keeps them.

    aiohttp-based providers put them on the error (``UpstreamHTTPError.headers``);
    SDK-based ones on its response (``openai`` and ``anthropic``
    ``APIStatusError.response.headers``). Both are case-insensitive mappings.
    """
    for headers in (getattr(exc, "headers", None), getattr(getattr(exc, "response", None), "headers", None)):
        if isinstance(headers, Mapping):
            return headers
    return None


@dataclass(frozen=True)
class _MemberFailure:
    """One member's failure in a dispatch, and when the chain observed it.

    For an HTTP refusal that is when its response arrived, which is the moment a
    ``Retry-After`` delay counts from (RFC 9110 §10.2.3).
    """

    idx: int
    exc: Exception
    observed_at: datetime


def _is_rate_limit(exc: Exception) -> bool:
    """A member's refusal for lack of quota: a known reset, or HTTP 429 without one."""
    return isinstance(exc, ProviderRateLimitResetError) or status_code_of(exc) == 429


def _stated_available_at(failure: _MemberFailure) -> datetime | None:
    """When the provider said a rate-limited member may answer again, or ``None``.

    Only a provider's own statement counts: the reset of a ``ProviderRateLimitResetError``
    (a quota's ``resets_at``), or a valid ``Retry-After`` on a plain HTTP 429, counted
    from that member's response. A plain 429 without a valid ``Retry-After`` states
    nothing, and neither does any other failure.
    """
    exc = failure.exc
    if isinstance(exc, ProviderRateLimitResetError):
        return exc.retry_at
    if not _is_rate_limit(exc):
        return None
    return _retry_after_at(_response_headers(exc), failure.observed_at)


@dataclass(frozen=True)
class _Hold:
    """Until when a member is held back, and the refusal that said so."""

    until: datetime
    reason: str


class _MemberAvailability:
    """When each member of one chain may answer again after a rate limit.

    One record per ``MultiLLMProvider`` instance, shared by every dispatch on it and by
    its ``with_config`` wrappers, and kept only in that process's memory. A
    ``MemoryEngine`` builds separate chains for the default, retain, reflect and
    consolidation operations (and mental-model refresh when overridden), so each keeps
    its own record, as do the API and worker processes. Without it each dispatch asked
    every member again: a retain deferred to the earliest availability was reclaimed at
    once, and each reclaim re-asked the members whose quota reopens days later. With 34
    worker slots that recycling multiplied 429s about 47-fold and cut completions.

    A hold is set only from a time the provider stated (``_stated_available_at``). A
    plain 429 without one sets no hold: the member, which may be refusing only some
    requests, stays available to every other dispatch. A refusal only ever moves a
    member's availability later; a success clears it. The lock is a thread lock held for
    no ``await``, so it is safe across event loops.
    """

    def __init__(self) -> None:
        self._holds: dict[int, _Hold] = {}
        self._lock = threading.Lock()

    def held(self, idx: int, now: datetime) -> _Hold | None:
        """Member ``idx``'s hold, if it lasts beyond ``now``."""
        with self._lock:
            hold = self._holds.get(idx)
        return hold if hold is not None and hold.until > now else None

    def refused(self, idx: int, until: datetime, reason: str) -> None:
        """Member ``idx`` refused until ``until``. A known later time is kept."""
        with self._lock:
            known = self._holds.get(idx)
            if known is None or until > known.until:
                self._holds[idx] = _Hold(until, reason)

    def served(self, idx: int) -> None:
        """Member ``idx`` answered, so nothing holds it back."""
        with self._lock:
            self._holds.pop(idx, None)


def _metadata_matches(actual: Any, expected: str) -> bool:
    """Whether a retain item's metadata value matches a route's value.

    Retain metadata is free-form JSON while a route value is always a string, so
    compare on the string form. A list/tuple/set value matches when any of its
    entries does, which is what makes ``{"labels": ["pii", "eu"]}`` routable.
    """
    if isinstance(actual, (list, tuple, set, frozenset)):
        return any(_metadata_matches(entry, expected) for entry in actual)
    if actual is None or isinstance(actual, dict):
        return False
    if isinstance(actual, bool):
        # str(True) is "True"; JSON booleans should match "true"/"false".
        return str(actual).lower() == expected.lower()
    return str(actual) == expected


class _WeightedRoundRobin:
    """Smooth weighted round-robin scheduler (nginx SWRR).

    Produces a starting member index per request such that, over time, member
    ``i`` is chosen in proportion to ``weights[i]`` while keeping selections
    interleaved rather than bursty. Uniform weights degrade to plain round-robin.
    The tiny selection critical section is mutex-guarded so concurrent callers
    don't corrupt the running totals (they may still interleave, which only
    affects distribution, never correctness).
    """

    def __init__(self, weights: list[int]) -> None:
        self._weights = list(weights)
        self._current = [0] * len(weights)
        self._total = sum(weights)
        self._lock = threading.Lock()

    def next(self) -> int:
        with self._lock:
            best = 0
            for i, w in enumerate(self._weights):
                self._current[i] += w
                if self._current[i] > self._current[best]:
                    best = i
            self._current[best] -= self._total
            return best


class MultiLLMProvider:
    """Route LLM calls across multiple members per the configured strategy."""

    def __init__(self, members: list[LLMProvider], strategy: LLMStrategyConfig) -> None:
        if not members:
            raise ValueError("MultiLLMProvider requires at least one member")
        self._members = members
        self._strategy = strategy

        weights = strategy.weights or [1] * len(members)
        if len(weights) != len(members):
            raise ValueError(
                f"LLM strategy 'weights' has {len(weights)} entries but the chain has "
                f"{len(members)} members (primary + indexed); they must match."
            )
        self._scheduler = _WeightedRoundRobin(weights)
        self._availability = _MemberAvailability()

        if strategy.mode == LLM_STRATEGY_METADATA:
            for route in strategy.routes or []:
                if route.member >= len(members):
                    raise ValueError(
                        f"LLM metadata route {route.key}={route.value!r} selects member {route.member}, "
                        f"but the chain has members 0..{len(members) - 1}."
                    )

    # ── routing ────────────────────────────────────────────────────────────────

    def _member_order(self) -> list[int]:
        """Indices to try, in order, for one request."""
        n = len(self._members)
        if self._strategy.mode == LLM_STRATEGY_METADATA:
            # A metadata member is chosen per item by the retain path, which then
            # calls that member directly. Anything reaching the chain itself has
            # no item to route on, so it stays on the primary and does not fail
            # over into another member's lane.
            return [0]
        if self._strategy.mode == LLM_STRATEGY_FAILOVER:
            return list(range(n))
        start = self._scheduler.next()
        return [(start + i) % n for i in range(n)]

    def member_for_metadata(self, metadata: dict[str, Any] | None) -> LLMProvider | None:
        """The member selected by a retained item's metadata, or ``None``.

        ``None`` means "nothing to re-bind": either the chain is not in metadata
        mode, or no route matched and the caller's existing primary binding is
        already the right one. The first matching route in declared order wins,
        so overlapping routes are resolved by configuration order rather than
        rejected — one item is one prompt, so there is never more than one item
        to satisfy.
        """
        if self._strategy.mode != LLM_STRATEGY_METADATA or not metadata:
            return None
        for route in self._strategy.routes or []:
            if _metadata_matches(metadata.get(route.key), route.value):
                return self._members[route.member]
        return None

    async def _dispatch(self, method_name: str, **kwargs: Any) -> Any:
        order = self._member_order()
        now = datetime.now(UTC)
        # A member held by an earlier refusal's stated time is not asked again until
        # then; the rest keep the strategy's order.
        ready = [idx for idx in order if self._availability.held(idx, now) is None]
        if len(ready) < len(order):
            logger.debug("LLM members %s are rate limited; %s skips them", sorted(set(order) - set(ready)), method_name)
        failures: list[_MemberFailure] = []
        for position, idx in enumerate(ready):
            member = self._members[idx]
            try:
                result = await getattr(member, method_name)(**kwargs)
            except BaseException as e:  # noqa: BLE001 - re-raised unless it should fail over
                if not _should_failover(e):
                    raise
                failure = _MemberFailure(idx, e, datetime.now(UTC))
                failures.append(failure)
                if (until := _stated_available_at(failure)) is not None:
                    self._availability.refused(idx, until, str(e))
                remaining = len(ready) - position - 1
                logger.warning(
                    "LLM member %d (%s/%s) failed on %s: %s%s",
                    idx,
                    member.provider,
                    member.model,
                    method_name,
                    e,
                    f"; trying next member ({remaining} left)" if remaining else "; no members left",
                )
            else:
                self._availability.served(idx)
                return result
        # No member answered. If each was rate limited, now or still from before, defer
        # to the first member's availability; otherwise surface the last failure that was
        # not a rate limit, so it is neither turned into a deferral nor hidden behind
        # another member's quota.
        if all(_is_rate_limit(f.exc) for f in failures):
            raise self._rate_limit_deferral(order, failures) from (failures[-1].exc if failures else None)
        raise next(f.exc for f in reversed(failures) if not _is_rate_limit(f.exc))

    def _rate_limit_deferral(self, order: list[int], failures: list[_MemberFailure]) -> ProviderRateLimitResetError:
        """The deferral for a chain in which every member is rate limited.

        The chain is available at the earliest moment any of its members may answer.
        A held member counts from its hold, which this dispatch's refusals have just
        updated. A member that answered this dispatch with a plain 429 and no valid
        ``Retry-After`` counts from the end of the chain plus the worker's ordinary task
        retry backoff, so the operation waits a real backoff without the provider having
        named a time. Any other member is available now: its hold has passed, or another
        dispatch has just been served by it. The deferral is therefore never in the past.

        Raising this rather than the last member's error keeps the outcome independent of
        the rotation order. The worker turns it into a deferral that spends no retry, so
        rate limits alone never exhaust an operation's retries; and the operation is not
        parked past the first member's availability.
        """
        now = datetime.now(UTC)
        backoff_end = now + timedelta(seconds=get_config().worker_task_retry_backoff_seconds)
        holds = {idx: self._availability.held(idx, now) for idx in order}
        unstated = {f.idx for f in failures if _stated_available_at(f) is None}

        def available(idx: int) -> datetime:
            hold = holds[idx]
            at = hold.until if hold else now
            return max(at, backoff_end) if idx in unstated else at

        retry_at = min(available(idx) for idx in order)
        errors = {f.idx: f.exc for f in failures}

        def describe(idx: int) -> str:
            hold = holds[idx]
            if idx in errors:
                return f"member {idx}: {errors[idx]}"
            if hold is None:
                return f"member {idx}: no longer rate limited"
            return f"member {idx}: rate limited until {hold.until.isoformat()} ({hold.reason})"

        detail = "; ".join(describe(idx) for idx in order)
        return ProviderRateLimitResetError(
            retry_at=retry_at,
            message=f"All {len(order)} LLM members are rate limited; first available at {retry_at.isoformat()} ({detail})",
        )

    async def call(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return await self._dispatch("call", messages=messages, **kwargs)

    async def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> "LLMToolCallResult":
        return await self._dispatch("call_with_tools", messages=messages, tools=tools, **kwargs)

    # ── lifecycle ────────────────────────────────────────────────────────────────

    async def verify_connection(self) -> None:
        """Strictly verify the primary; soft-verify the rest (warn, don't fail).

        A failover member being unreachable at startup must not block the server —
        it may come back before it's needed. The primary is the steady-state path,
        so its failure is still surfaced (the caller already wraps this in a
        warn-only try/except at startup).
        """
        await self._members[0].verify_connection()
        for member in self._members[1:]:
            try:
                await member.verify_connection()
            except Exception as e:  # noqa: BLE001 - soft verification
                logger.warning(
                    "Failover LLM member %s/%s failed connection verification: %s. "
                    "It will be tried at request time if the primary fails.",
                    member.provider,
                    member.model,
                    e,
                )

    def supports_vision(self) -> bool | None:
        """Whether EVERY member can accept images — the opposite of batch routing.

        Batch capacity may live on one member because the batch path picks that
        member deliberately. Vision cannot: any call may fail over to any member,
        so a chain is only safe for images if none of its members would drop
        them. One ``False`` makes the chain False; otherwise an unknown member
        makes the whole chain unknown.
        """
        answers = [member.supports_vision() for member in self._members]
        if any(answer is False for answer in answers):
            return False
        if any(answer is None for answer in answers):
            return None
        return True

    # ── batch routing ───────────────────────────────────────────────────────────

    async def supports_batch_api(self) -> bool:
        """Whether ANY member supports the batch API.

        The single-provider path delegates to the primary, but in a multi-LLM
        chain batch capacity may live on a secondary member (e.g. an ``openai`` /
        ``groq`` fallback behind a non-batch primary). Mirroring the failover
        semantics, the batch path can proceed as long as one member can serve it.
        """
        return (await self.batch_provider_impl()) is not None

    async def batch_provider_impl(self, account_key: str | None = None) -> "LLMInterface | None":
        """The implementation serving batch, or ``None`` when no member can.

        Selection is deterministic by declared member order (primary first), so a
        fresh batch goes to the first batch-capable member — the whole batch
        lifecycle (submit → poll → retrieve) must target a single provider
        account, and it does not fail over: a batch already submitted to one
        account cannot be polled from another.

        Declared order is *not* enough to resume one, though. The chain can be
        reordered or extended across a restart, and two members of the same
        provider on different accounts look identical by provider name, so
        "first capable member" can resolve to an account that never saw the
        batch (#3671). A resume therefore passes the ``account_key`` recorded at
        submit time and gets back the member that owns the batch, or ``None`` —
        never a lookalike.
        """
        for member in self._members:
            impl = await member.batch_provider_impl(account_key)
            if impl is not None:
                return impl
        return None

    async def cleanup(self) -> None:
        for member in self._members:
            await member.cleanup()

    def with_config(
        self,
        config: Any,
        *,
        bank_id: str | None = None,
        operation: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ConfiguredLLMProvider":
        """Mirror ``LLMProvider.with_config`` so the strategy runs inside the
        per-operation configured wrapper (gemini-safety + trace contextvars wrap
        every member call)."""
        from .llm_trace import LLMTraceContext
        from .llm_wrapper import ConfiguredLLMProvider

        trace_ctx = None
        if bank_id is not None or operation is not None or metadata:
            trace_ctx = LLMTraceContext(
                bank_id=bank_id,
                operation=operation,
                metadata=dict(metadata or {}),
                trace_id=str(uuid.uuid4()),
                operation_span_id=str(uuid.uuid4()),
            )
        return ConfiguredLLMProvider(self, config.llm_gemini_safety_settings, trace_ctx)

    # ── attribute passthrough ────────────────────────────────────────────────────

    @property
    def members(self) -> list[LLMProvider]:
        return self._members

    @property
    def strategy(self) -> LLMStrategyConfig:
        return self._strategy

    def __getattr__(self, name: str) -> Any:
        # Anything not defined here (provider, model, api_key, base_url,
        # _provider_impl, mock helpers, ...) delegates to the primary member so
        # existing call sites keep working unchanged. The batch helpers above are
        # defined precisely because the primary is the wrong answer for them.
        return getattr(object.__getattribute__(self, "_members")[0], name)
