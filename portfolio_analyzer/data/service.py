"""Shared market-data access with a per-conversation, time-limited cache.

Large provider objects (price histories, fundamentals, news) are kept here
instead of in ADK session state, which should stay small and JSON-friendly.
Entries are keyed by the conversation id stored in session state, so a new
conversation can never see another conversation's data. Every result reports
whether it came from the cache or was freshly retrieved, and when.
"""

import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Generic, Mapping, TypeVar

from ..timing import TimingCollector
from .financial_statements import (
    CompanyStatements,
    StatementsProvider,
    YahooFinanceStatementsProvider,
)
from .fundamentals import (
    CompanyFundamentals,
    FundamentalsError,
    FundamentalsProvider,
    YahooFinanceFundamentalsProvider,
)
from .market_data import FXRateProvider, PriceHistoryProvider, YahooFinanceProvider
from .news import CompanyNews, NewsDataError, NewsProvider, YahooFinanceNewsProvider
from .portfolio import Portfolio
from .research import (
    Evidence,
    MAX_CUMULATIVE_RESEARCH_SECONDS,
    MAX_TOPICS_PER_COMPANY_TURN,
    ResearchCache,
    ResearchClient,
    TASK_BUDGET_SECONDS,
    TurnResearchBudget,
    WebClient,
)
from .snapshot import AnalysisSnapshot, HoldingKey, build_analysis_snapshot

T = TypeVar("T")

DEFAULT_TTL = timedelta(minutes=30)


class AnalysisDataUnavailable(RuntimeError):
    """Raised when required price or FX data is unavailable."""

    def __init__(self, snapshot: AnalysisSnapshot) -> None:
        self.snapshot = snapshot
        details = "; ".join(
            f"{issue.data_kind} {issue.identifier}: {issue.message}"
            for issue in snapshot.issues
        )
        super().__init__(
            "Cannot calculate portfolio analytics because required market "
            f"data is unavailable: {details}. Retrieval was already retried; no data was "
            "substituted. A temporary failure may clear on a later attempt, so retry the "
            "request once (after refresh_market_data) before concluding that analysis is unavailable."
        )


@dataclass(frozen=True)
class Retrieved(Generic[T]):
    """A provider result plus where it came from and how old it is."""

    value: T
    fetched_at: datetime
    from_cache: bool
    age_minutes: float

    def metadata(self) -> dict[str, object]:
        return {
            "retrieval": "cache" if self.from_cache else "fresh",
            "retrieved_at": self.fetched_at.isoformat(),
            "age_minutes": round(self.age_minutes, 1),
        }


class MarketDataService:
    def __init__(
        self,
        *,
        price_provider: PriceHistoryProvider | None = None,
        fx_provider: FXRateProvider | None = None,
        fundamentals_provider: FundamentalsProvider | None = None,
        news_provider: NewsProvider | None = None,
        statements_provider: StatementsProvider | None = None,
        research_client: ResearchClient | None = None,
        ttl: timedelta = DEFAULT_TTL,
        clock: Callable[[], datetime] | None = None,
        period: str = "1y",
        interval: str = "1d",
        retries: int = 1,
        retry_delay_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        timing: TimingCollector | None = None,
    ) -> None:
        self._timing = timing
        yahoo = None
        if price_provider is None or fx_provider is None:
            yahoo = YahooFinanceProvider(timing=timing)
        self._price_provider = price_provider or yahoo
        self._fx_provider = fx_provider or yahoo
        self._fundamentals_provider = fundamentals_provider
        self._news_provider = news_provider
        self._statements_provider = statements_provider
        self._research_client = research_client
        self._ttl = ttl
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.period = period
        self.interval = interval
        self._retries = retries
        self._retry_delay = retry_delay_seconds
        self._sleep = sleep
        self._cache: dict[tuple[str, str, str], tuple[object, datetime]] = {}
        self._cache_lock = threading.Lock()
        self._key_locks: dict[tuple[str, str, str], threading.Lock] = {}
        self._research_caches: dict[str, ResearchCache] = {}
        self._research_budget: TurnResearchBudget | None = None
        self._max_research_topics_per_company = MAX_TOPICS_PER_COMPANY_TURN
        self._max_research_seconds_per_turn = MAX_CUMULATIVE_RESEARCH_SECONDS
        self._per_research_task_seconds = TASK_BUDGET_SECONDS

    def configure_research_budget(
        self,
        *,
        max_topics_per_company: int = MAX_TOPICS_PER_COMPANY_TURN,
        max_cumulative_seconds: float = MAX_CUMULATIVE_RESEARCH_SECONDS,
        per_task_seconds: float = TASK_BUDGET_SECONDS,
    ) -> None:
        self._max_research_topics_per_company = max_topics_per_company
        self._max_research_seconds_per_turn = max_cumulative_seconds
        self._per_research_task_seconds = per_task_seconds

    def begin_research_turn(self) -> TurnResearchBudget:
        """Reset per-turn research budgets at the start of a user turn."""
        budget = TurnResearchBudget(
            max_topics_per_company=self._max_research_topics_per_company,
            max_cumulative_seconds=self._max_research_seconds_per_turn,
            per_task_seconds=self._per_research_task_seconds,
        )
        with self._cache_lock:
            self._research_budget = budget
        return budget

    def get_research_budget(self) -> TurnResearchBudget:
        with self._cache_lock:
            if self._research_budget is None:
                self._research_budget = TurnResearchBudget(
                    max_topics_per_company=self._max_research_topics_per_company,
                    max_cumulative_seconds=self._max_research_seconds_per_turn,
                    per_task_seconds=self._per_research_task_seconds,
                )
            return self._research_budget

    def get_research_cache(self, conversation_id: str) -> ResearchCache:
        with self._cache_lock:
            cache = self._research_caches.get(conversation_id)
            if cache is None:
                cache = ResearchCache()
                self._research_caches[conversation_id] = cache
            return cache

    def get_research_client(self) -> ResearchClient:
        with self._cache_lock:
            if self._research_client is None:
                self._research_client = WebClient()
            return self._research_client

    def record_research_timing(
        self,
        *,
        ticker: str,
        topic: str,
        period: str,
        status: str,
        start_perf: float,
        stats: dict[str, object] | None = None,
    ) -> None:
        if self._timing:
            self._timing.record_research_call(
                ticker=ticker,
                topic=topic,
                period=period,
                status=status,
                start_perf=start_perf,
                stats=stats,
            )

    def set_timing(self, timing: TimingCollector | None) -> None:
        """Attach or detach a per-turn timing collector (propagated to default Yahoo providers)."""
        self._timing = timing
        for provider in (self._price_provider, self._fx_provider, self._statements_provider):
            if hasattr(provider, "set_timing"):
                provider.set_timing(timing)

    def get_snapshot(
        self,
        conversation_id: str,
        portfolio: Portfolio,
        provider_symbols: Mapping[HoldingKey, str],
        base_currency: str,
    ) -> Retrieved[AnalysisSnapshot]:
        """Prices and FX rates for the original portfolio's holdings."""

        def fetch() -> AnalysisSnapshot:
            snapshot = build_analysis_snapshot(
                portfolio,
                base_currency=base_currency,
                provider_symbols=provider_symbols,
                price_provider=self._price_provider,
                fx_provider=self._fx_provider,
                period=self.period,
                interval=self.interval,
            )
            if snapshot.issues:
                raise AnalysisDataUnavailable(snapshot)
            return snapshot

        return self._get(conversation_id, "snapshot", "portfolio", fetch)

    def get_fundamentals(
        self, conversation_id: str, provider_symbol: str
    ) -> Retrieved[CompanyFundamentals]:
        with self._cache_lock:
            if self._fundamentals_provider is None:
                self._fundamentals_provider = YahooFinanceFundamentalsProvider()
            provider = self._fundamentals_provider
        return self._get(
            conversation_id,
            "fundamentals",
            provider_symbol,
            lambda: provider.get_company_fundamentals(provider_symbol),
        )

    def get_statements(
        self, conversation_id: str, provider_symbol: str
    ) -> Retrieved[CompanyStatements]:
        with self._cache_lock:
            if self._statements_provider is None:
                self._statements_provider = YahooFinanceStatementsProvider(timing=self._timing)
            provider = self._statements_provider
        return self._get(
            conversation_id,
            "statements",
            provider_symbol,
            lambda: provider.get_company_statements(provider_symbol),
        )

    def get_research(
        self, conversation_id: str, identifier: str, gather: Callable[[ResearchClient], Evidence]
    ) -> Retrieved[Evidence]:
        """Cached web research; ``identifier`` must describe the whole query."""
        with self._cache_lock:
            if self._research_client is None:
                self._research_client = WebClient()
            client = self._research_client
        return self._get(conversation_id, "research", identifier, lambda: gather(client))

    def get_news(
        self, conversation_id: str, provider_symbol: str
    ) -> Retrieved[CompanyNews]:
        with self._cache_lock:
            if self._news_provider is None:
                self._news_provider = YahooFinanceNewsProvider()
            provider = self._news_provider
        return self._get(
            conversation_id,
            "news",
            provider_symbol,
            lambda: provider.get_company_news(provider_symbol),
        )

    def invalidate(self, conversation_id: str) -> int:
        """Drop everything cached for a conversation; returns entries removed."""
        with self._cache_lock:
            keys = [key for key in self._cache if key[0] == conversation_id]
            for key in keys:
                del self._cache[key]
            lock_keys = [key for key in self._key_locks if key[0] == conversation_id]
            for key in lock_keys:
                if not self._key_locks[key].locked():
                    del self._key_locks[key]
            self._research_caches.pop(conversation_id, None)
        return len(keys)

    def _get(
        self,
        conversation_id: str,
        kind: str,
        identifier: str,
        fetch: Callable[[], T],
    ) -> Retrieved[T]:
        key = (conversation_id, kind, identifier)
        started = time.perf_counter()
        with self._cache_lock:
            now = self._clock()
            cached = self._cache.get(key)
            if cached is not None and now - cached[1] <= self._ttl:
                if self._timing:
                    self._timing.record_data_request(
                        kind=kind, identifier=identifier, from_cache=True,
                        attempts=0, start_perf=started,
                    )
                return Retrieved(
                    value=cached[0],  # type: ignore[arg-type]
                    fetched_at=cached[1],
                    from_cache=True,
                    age_minutes=(now - cached[1]).total_seconds() / 60,
                )
            key_lock = self._key_locks.setdefault(key, threading.Lock())

        with key_lock:
            with self._cache_lock:
                now = self._clock()
                cached = self._cache.get(key)
                if cached is not None and now - cached[1] <= self._ttl:
                    if self._timing:
                        self._timing.record_data_request(
                            kind=kind, identifier=identifier, from_cache=True,
                            attempts=0, start_perf=started,
                        )
                    return Retrieved(
                        value=cached[0],  # type: ignore[arg-type]
                        fetched_at=cached[1],
                        from_cache=True,
                        age_minutes=(now - cached[1]).total_seconds() / 60,
                    )
            fetch_start = time.perf_counter()
            attempts_box = [0]
            try:
                value = self._fetch_with_retry(kind, fetch, attempts_box)
            except Exception as error:
                if self._timing:
                    self._timing.record_data_request(
                        kind=kind, identifier=identifier, from_cache=False,
                        attempts=max(1, attempts_box[0]), start_perf=fetch_start,
                        error=type(error).__name__,
                    )
                raise
            now = self._clock()
            with self._cache_lock:
                self._cache[key] = (value, now)
            if self._timing:
                self._timing.record_data_request(
                    kind=kind, identifier=identifier, from_cache=False,
                    attempts=attempts_box[0], start_perf=fetch_start,
                )
            return Retrieved(value=value, fetched_at=now, from_cache=False, age_minutes=0.0)

    def _fetch_with_retry(
        self, kind: str, fetch: Callable[[], T], attempts_box: list[int]
    ) -> T:
        """Retry once-failed fundamentals, statements and news lookups.

        Yahoo's info and statement endpoints fail intermittently, so a single
        failure is not treated as final. Failures are never cached, and prices
        (already retried per symbol), research and permanent input errors are not
        retried here.
        """
        if kind not in ("fundamentals", "statements", "news"):
            attempts_box[0] = 1
            return fetch()
        for attempt in range(self._retries + 1):
            attempts_box[0] = attempt + 1
            try:
                return fetch()
            except (FundamentalsError, NewsDataError):
                if attempt == self._retries:
                    raise
                self._sleep(self._retry_delay * (attempt + 1))
        raise AssertionError("unreachable")
