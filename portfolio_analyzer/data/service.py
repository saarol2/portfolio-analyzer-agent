"""Shared market-data access with a per-conversation, time-limited cache.

Large provider objects (price histories, fundamentals, news) are kept here
instead of in ADK session state, which should stay small and JSON-friendly.
Entries are keyed by the conversation id stored in session state, so a new
conversation can never see another conversation's data. Every result reports
whether it came from the cache or was freshly retrieved, and when.
"""

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Generic, Mapping, TypeVar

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
from .research import Evidence, ResearchClient, WebClient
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
    ) -> None:
        yahoo = None
        if price_provider is None or fx_provider is None:
            yahoo = YahooFinanceProvider()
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
        if self._statements_provider is None:
            self._statements_provider = YahooFinanceStatementsProvider()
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
        if self._research_client is None:
            self._research_client = WebClient()
        client = self._research_client
        return self._get(conversation_id, "research", identifier, lambda: gather(client))

    def get_news(
        self, conversation_id: str, provider_symbol: str
    ) -> Retrieved[CompanyNews]:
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
        keys = [key for key in self._cache if key[0] == conversation_id]
        for key in keys:
            del self._cache[key]
        return len(keys)

    def _get(
        self,
        conversation_id: str,
        kind: str,
        identifier: str,
        fetch: Callable[[], T],
    ) -> Retrieved[T]:
        key = (conversation_id, kind, identifier)
        now = self._clock()
        cached = self._cache.get(key)
        if cached is not None and now - cached[1] <= self._ttl:
            return Retrieved(
                value=cached[0],  # type: ignore[arg-type]
                fetched_at=cached[1],
                from_cache=True,
                age_minutes=(now - cached[1]).total_seconds() / 60,
            )
        value = self._fetch_with_retry(kind, fetch)
        self._cache[key] = (value, now)
        return Retrieved(value=value, fetched_at=now, from_cache=False, age_minutes=0.0)

    def _fetch_with_retry(self, kind: str, fetch: Callable[[], T]) -> T:
        """Retry once-failed fundamentals, statements and news lookups.

        Yahoo's info and statement endpoints fail intermittently, so a single
        failure is not treated as final. Failures are never cached, and prices
        (already retried per symbol), research and permanent input errors are not
        retried here.
        """
        if kind not in ("fundamentals", "statements", "news"):
            return fetch()
        for attempt in range(self._retries + 1):
            try:
                return fetch()
            except (FundamentalsError, NewsDataError):
                if attempt == self._retries:
                    raise
                self._sleep(self._retry_delay * (attempt + 1))
        raise AssertionError("unreachable")
