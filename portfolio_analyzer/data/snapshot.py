"""Price and FX data shared by one analysis, with request-scoped de-duplication."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, Mapping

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
from .portfolio import Portfolio

HoldingKey = tuple[str, str]


@dataclass(frozen=True)
class RetrievalIssue:
    data_kind: Literal["price_history", "fx_history"]
    identifier: str
    message: str


@dataclass(frozen=True)
class AnalysisSnapshot:
    portfolio: Portfolio
    base_currency: str
    provider_symbols: Mapping[HoldingKey, str]
    price_histories: Mapping[HoldingKey, PriceHistory]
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
    period: str = "1y",
    interval: str = "1d",
) -> AnalysisSnapshot:
    """Fetch each distinct provider symbol and FX pair at most once per run.

    Expected provider data errors are retained as explicit issues rather than
    treated as valid data. Unexpected exceptions are not hidden.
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

    unique_symbols = list(dict.fromkeys(normalized_symbols.values()))
    currencies = sorted(
        {
            holding.currency.upper()
            for holding in portfolio.holdings
            if holding.currency.upper() != normalized_base
        }
    )

    def fetch_price(provider_symbol: str) -> tuple[str, PriceHistory | None, MarketDataError | None]:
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
            return provider_symbol, None, error
        return provider_symbol, history, None

    def fetch_fx(currency: str) -> tuple[str, FXRateHistory | None, MarketDataError | None]:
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
            return currency, None, error
        return currency, history, None

    total_jobs = len(unique_symbols) + len(currencies)
    if total_jobs <= 1:
        price_results = [fetch_price(s) for s in unique_symbols]
        fx_results = [fetch_fx(c) for c in currencies]
    else:
        with ThreadPoolExecutor(max_workers=min(4, total_jobs)) as pool:
            price_futures = [pool.submit(fetch_price, s) for s in unique_symbols]
            fx_futures = [pool.submit(fetch_fx, c) for c in currencies]
            price_results = [f.result() for f in price_futures]
            fx_results = [f.result() for f in fx_futures]

    for provider_symbol, history, error in price_results:
        if history is not None:
            price_cache[provider_symbol] = history
            warnings.extend(
                f"{provider_symbol}: {warning}" for warning in history.warnings
            )
        elif error is not None:
            failed_price_cache[provider_symbol] = error

    for key, provider_symbol in normalized_symbols.items():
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

    fx_histories: dict[str, FXRateHistory] = {}
    for currency, history, error in fx_results:
        if history is not None:
            fx_histories[currency] = history
            warnings.extend(
                f"{currency}/{normalized_base}: {warning}"
                for warning in history.warnings
            )
        elif error is not None:
            issues.append(
                RetrievalIssue(
                    data_kind="fx_history",
                    identifier=f"{currency}/{normalized_base}",
                    message=str(error),
                )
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
