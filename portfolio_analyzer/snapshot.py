"""Per-analysis shared market-data snapshot with request-scoped de-duplication."""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, Mapping

from .fundamentals import (
    CompanyFundamentals,
    FundamentalsError,
    FundamentalsProvider,
)
from .market_data import (
    FXRateHistory,
    FXRateProvider,
    MarketDataError,
    MarketDataUnavailable,
    PriceHistory,
    PriceHistoryProvider,
    current_fx_rates_to_base,
    dated_fx_rates_to_base,
)
from .news import CompanyNews, NewsDataError, NewsProvider, NewsUnavailable
from .portfolio import Portfolio

HoldingKey = tuple[str, str]


@dataclass(frozen=True)
class RetrievalIssue:
    data_kind: Literal["price_history", "fx_history", "fundamentals", "news"]
    identifier: str
    message: str


@dataclass(frozen=True)
class AnalysisSnapshot:
    portfolio: Portfolio
    base_currency: str
    provider_symbols: Mapping[HoldingKey, str]
    price_histories: Mapping[HoldingKey, PriceHistory]
    fundamentals: Mapping[HoldingKey, CompanyFundamentals]
    news: Mapping[HoldingKey, CompanyNews]
    fx_histories: Mapping[str, FXRateHistory]
    current_fx_rates_to_base: Mapping[str, Decimal]
    dated_fx_rates_to_base: Mapping[str, Mapping[date, Decimal]]
    issues: tuple[RetrievalIssue, ...]
    warnings: tuple[str, ...]
    created_at: datetime


class SnapshotInputError(ValueError):
    """Raised when a snapshot cannot be prepared from the supplied inputs."""


def build_analysis_snapshot(
    portfolio: Portfolio,
    *,
    base_currency: str,
    provider_symbols: Mapping[HoldingKey, str],
    price_provider: PriceHistoryProvider,
    fx_provider: FXRateProvider,
    fundamentals_provider: FundamentalsProvider | None = None,
    news_provider: NewsProvider | None = None,
    period: str = "1y",
    interval: str = "1d",
) -> AnalysisSnapshot:
    """Fetch each distinct provider symbol and FX pair at most once per run.

    Optional fundamentals and news are shared by provider symbol as well.
    Expected provider data errors are retained as explicit issues, allowing a
    caller to present partial data without treating unavailable data as valid.
    Unexpected exceptions are not hidden.
    """
    normalized_base = _normalize_currency(base_currency)
    holding_key_order = tuple(
        dict.fromkeys(
            (holding.symbol, holding.exchange)
            for holding in portfolio.holdings
        )
    )
    holding_keys = set(holding_key_order)
    if not holding_key_order:
        raise SnapshotInputError("Cannot build a snapshot for an empty portfolio.")

    supplied_keys = set(provider_symbols)
    missing_keys = sorted(holding_keys - supplied_keys)
    extra_keys = sorted(supplied_keys - holding_keys)
    if missing_keys or extra_keys:
        details: list[str] = []
        if missing_keys:
            details.append(
                "Missing provider symbols for "
                + ", ".join(f"{symbol}/{exchange}" for symbol, exchange in missing_keys)
            )
        if extra_keys:
            details.append(
                "Unused provider-symbol entries for "
                + ", ".join(f"{symbol}/{exchange}" for symbol, exchange in extra_keys)
            )
        raise SnapshotInputError("; ".join(details) + ".")

    normalized_symbols: dict[HoldingKey, str] = {}
    for key in holding_key_order:
        supplied_symbol = provider_symbols[key]
        if not isinstance(supplied_symbol, str):
            raise SnapshotInputError(
                f"Provider symbol for {key[0]}/{key[1]} must be a string."
            )
        provider_symbol = supplied_symbol.strip()
        if not provider_symbol:
            raise SnapshotInputError(
                f"Provider symbol for {key[0]}/{key[1]} must not be empty."
            )
        normalized_symbols[key] = provider_symbol

    issues: list[RetrievalIssue] = []
    warnings: list[str] = []
    price_cache: dict[str, PriceHistory] = {}
    failed_price_cache: dict[str, MarketDataError] = {}
    price_histories: dict[HoldingKey, PriceHistory] = {}
    fundamentals_cache: dict[str, CompanyFundamentals] = {}
    failed_fundamentals_cache: dict[str, FundamentalsError] = {}
    fundamentals_by_holding: dict[HoldingKey, CompanyFundamentals] = {}
    news_cache: dict[str, CompanyNews] = {}
    failed_news_cache: dict[str, NewsDataError] = {}
    news_by_holding: dict[HoldingKey, CompanyNews] = {}

    for key, provider_symbol in normalized_symbols.items():
        if provider_symbol not in price_cache and provider_symbol not in failed_price_cache:
            try:
                history = price_provider.get_price_history(
                    provider_symbol,
                    period=period,
                    interval=interval,
                )
                if not history.bars:
                    raise MarketDataUnavailable(
                        f"Price history for {provider_symbol!r} is empty."
                    )
            except MarketDataError as error:
                failed_price_cache[provider_symbol] = error
            else:
                price_cache[provider_symbol] = history
                warnings.extend(
                    f"{provider_symbol}: {warning}" for warning in history.warnings
                )

        if provider_symbol in price_cache:
            price_histories[key] = price_cache[provider_symbol]
        else:
            error = failed_price_cache[provider_symbol]
            issues.append(
                RetrievalIssue(
                    data_kind="price_history",
                    identifier=f"{key[0]}/{key[1]} ({provider_symbol})",
                    message=str(error),
                )
            )

        if news_provider is not None:
            if (
                provider_symbol not in news_cache
                and provider_symbol not in failed_news_cache
            ):
                try:
                    company_news = news_provider.get_company_news(provider_symbol)
                    if company_news.provider_symbol != provider_symbol:
                        raise NewsDataError(
                            f"News provider returned "
                            f"{company_news.provider_symbol!r} for "
                            f"{provider_symbol!r}."
                        )
                    if not company_news.articles:
                        raise NewsUnavailable(
                            f"News provider returned no usable articles for "
                            f"{provider_symbol!r}."
                        )
                except NewsDataError as error:
                    failed_news_cache[provider_symbol] = error
                else:
                    news_cache[provider_symbol] = company_news
                    warnings.extend(
                        f"{provider_symbol}: {warning}"
                        for warning in company_news.warnings
                    )

            if provider_symbol in news_cache:
                news_by_holding[key] = news_cache[provider_symbol]
            else:
                error = failed_news_cache[provider_symbol]
                issues.append(
                    RetrievalIssue(
                        data_kind="news",
                        identifier=f"{key[0]}/{key[1]} ({provider_symbol})",
                        message=str(error),
                    )
                )

        if fundamentals_provider is not None:
            if (
                provider_symbol not in fundamentals_cache
                and provider_symbol not in failed_fundamentals_cache
            ):
                try:
                    fundamentals = fundamentals_provider.get_company_fundamentals(
                        provider_symbol
                    )
                    if fundamentals.provider_symbol != provider_symbol:
                        raise FundamentalsError(
                            f"Fundamentals provider returned "
                            f"{fundamentals.provider_symbol!r} for "
                            f"{provider_symbol!r}."
                        )
                except FundamentalsError as error:
                    failed_fundamentals_cache[provider_symbol] = error
                else:
                    fundamentals_cache[provider_symbol] = fundamentals
                    warnings.extend(
                        f"{provider_symbol}: {warning}"
                        for warning in fundamentals.warnings
                    )

            if provider_symbol in fundamentals_cache:
                fundamentals_by_holding[key] = fundamentals_cache[provider_symbol]
            else:
                error = failed_fundamentals_cache[provider_symbol]
                issues.append(
                    RetrievalIssue(
                        data_kind="fundamentals",
                        identifier=f"{key[0]}/{key[1]} ({provider_symbol})",
                        message=str(error),
                    )
                )

    currencies = sorted(
        {
            holding.currency.upper()
            for holding in portfolio.holdings
            if holding.currency.upper() != normalized_base
        }
    )
    fx_histories: dict[str, FXRateHistory] = {}
    for currency in currencies:
        try:
            history = fx_provider.get_fx_rate_history(
                currency,
                normalized_base,
                period=period,
                interval=interval,
            )
            if not history.bars:
                raise MarketDataUnavailable(
                    f"FX history for {currency}/{normalized_base} is empty."
                )
        except MarketDataError as error:
            issues.append(
                RetrievalIssue(
                    data_kind="fx_history",
                    identifier=f"{currency}/{normalized_base}",
                    message=str(error),
                )
            )
        else:
            fx_histories[currency] = history
            warnings.extend(
                f"{currency}/{normalized_base}: {warning}"
                for warning in history.warnings
            )

    current_rates = current_fx_rates_to_base(
        fx_histories,
        base_currency=normalized_base,
    )
    dated_rates = dated_fx_rates_to_base(
        fx_histories,
        base_currency=normalized_base,
    )

    return AnalysisSnapshot(
        portfolio=portfolio,
        base_currency=normalized_base,
        provider_symbols=MappingProxyType(normalized_symbols),
        price_histories=MappingProxyType(price_histories),
        fundamentals=MappingProxyType(fundamentals_by_holding),
        news=MappingProxyType(news_by_holding),
        fx_histories=MappingProxyType(fx_histories),
        current_fx_rates_to_base=MappingProxyType(current_rates),
        dated_fx_rates_to_base=MappingProxyType(
            {
                currency: MappingProxyType(rates)
                for currency, rates in dated_rates.items()
            }
        ),
        issues=tuple(issues),
        warnings=tuple(warnings),
        created_at=datetime.now(timezone.utc),
    )


def _normalize_currency(currency: str) -> str:
    normalized = currency.strip().upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise SnapshotInputError(f"Invalid base currency code: {currency!r}.")
    return normalized
