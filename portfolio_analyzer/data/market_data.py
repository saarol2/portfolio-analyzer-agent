"""Provider-neutral daily price history contracts and Yahoo Finance adapter."""

import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Callable, Mapping, Protocol

import pandas as pd

from ..timing import TimingCollector


@dataclass(frozen=True)
class PriceBar:
    date: date
    close: float
    adjusted_close: float | None


@dataclass(frozen=True)
class PriceHistory:
    symbol: str
    bars: tuple[PriceBar, ...]
    source: str
    fetched_at: datetime
    warnings: tuple[str, ...] = ()

    @property
    def latest(self) -> PriceBar:
        if not self.bars:
            raise ValueError("Price history contains no bars.")
        return self.bars[-1]


@dataclass(frozen=True)
class FXRateBar:
    date: date
    rate: float


@dataclass(frozen=True)
class FXRateHistory:
    source_currency: str
    target_currency: str
    bars: tuple[FXRateBar, ...]
    source: str
    fetched_at: datetime
    warnings: tuple[str, ...] = ()

    @property
    def latest(self) -> FXRateBar:
        if not self.bars:
            raise ValueError("FX rate history contains no bars.")
        return self.bars[-1]


class PriceHistoryProvider(Protocol):
    def get_price_history(
        self,
        symbol: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> PriceHistory:
        """Return normalized daily price history for a provider-specific symbol."""


class FXRateProvider(Protocol):
    def get_fx_rate_history(
        self,
        source_currency: str,
        target_currency: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> FXRateHistory:
        """Return target-currency units per one source-currency unit."""


class MarketDataError(RuntimeError):
    """Raised when a provider returns unusable market data."""


class MarketDataUnavailable(MarketDataError):
    """Raised when the provider has no price history for the requested symbol."""


class _YahooTicker(Protocol):
    def history(
        self,
        *,
        period: str,
        interval: str,
        auto_adjust: bool,
    ) -> pd.DataFrame: ...


class YahooFinanceProvider:
    """Fetch daily prices using yfinance; symbols must already be Yahoo-resolved."""

    def __init__(
        self,
        ticker_factory: Callable[[str], _YahooTicker] | None = None,
        *,
        attempts: int = 3,
        retry_delay_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        timing: TimingCollector | None = None,
    ) -> None:
        if ticker_factory is None:
            import yfinance

            ticker_factory = yfinance.Ticker
        if attempts < 1:
            raise ValueError("attempts must be at least 1.")
        self._ticker_factory = ticker_factory
        self._attempts = attempts
        self._retry_delay = retry_delay_seconds
        self._sleep = sleep
        self._timing = timing

    def set_timing(self, timing: TimingCollector | None) -> None:
        self._timing = timing

    def get_price_history(
        self,
        symbol: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> PriceHistory:
        if not symbol.strip():
            raise ValueError("A Yahoo Finance symbol is required.")
        symbol = symbol.strip()

        frame = self._get_history_frame(symbol, period=period, interval=interval)
        if "Close" not in frame.columns:
            raise MarketDataError(
                f"Yahoo Finance price history for {symbol!r} has no Close column."
            )

        has_adjusted_close = "Adj Close" in frame.columns
        bars: list[PriceBar] = []
        missing_close_count = 0
        missing_adjusted_count = 0

        for timestamp, row in frame.iterrows():
            close = _parse_price(row["Close"], symbol=symbol, field="Close")
            if close is None:
                missing_close_count += 1
                continue

            adjusted_close = None
            if has_adjusted_close:
                adjusted_close = _parse_price(
                    row["Adj Close"],
                    symbol=symbol,
                    field="Adj Close",
                )
                if adjusted_close is None:
                    missing_adjusted_count += 1
            else:
                missing_adjusted_count += 1

            bars.append(
                PriceBar(
                    date=_to_date(timestamp, symbol=symbol),
                    close=close,
                    adjusted_close=adjusted_close,
                )
            )

        if not bars:
            raise MarketDataUnavailable(
                f"Yahoo Finance returned no usable closing prices for {symbol!r}."
            )
        bars.sort(key=lambda bar: bar.date)

        warnings: list[str] = []
        if missing_close_count:
            warnings.append(
                f"Skipped {missing_close_count} row(s) without a closing price."
            )
        if missing_adjusted_count:
            warnings.append(
                f"Adjusted closing prices are missing for "
                f"{missing_adjusted_count} row(s)."
            )

        return PriceHistory(
            symbol=symbol,
            bars=tuple(bars),
            source="Yahoo Finance",
            fetched_at=datetime.now(timezone.utc),
            warnings=tuple(warnings),
        )

    def get_fx_rate_history(
        self,
        source_currency: str,
        target_currency: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> FXRateHistory:
        source = _normalize_currency_code(source_currency)
        target = _normalize_currency_code(target_currency)
        if source == target:
            raise ValueError("Source and target currencies must be different.")

        yahoo_symbol = f"{source}{target}=X"
        try:
            frame = self._get_history_frame(
                yahoo_symbol,
                period=period,
                interval=interval,
            )
        except MarketDataUnavailable as error:
            raise MarketDataUnavailable(
                f"Yahoo Finance has no FX history for {source}/{target} "
                f"({yahoo_symbol})."
            ) from error

        if "Close" not in frame.columns:
            raise MarketDataError(
                f"Yahoo Finance FX history for {source}/{target} "
                f"({yahoo_symbol}) has no Close column."
            )

        bars: list[FXRateBar] = []
        missing_count = 0
        for timestamp, row in frame.iterrows():
            rate = _parse_price(
                row["Close"],
                symbol=yahoo_symbol,
                field="FX Close",
            )
            if rate is None:
                missing_count += 1
                continue
            bars.append(FXRateBar(date=_to_date(timestamp, symbol=yahoo_symbol), rate=rate))

        if not bars:
            raise MarketDataUnavailable(
                f"Yahoo Finance returned no usable FX rates for {source}/{target}."
            )
        bars.sort(key=lambda bar: bar.date)
        warnings = (
            (f"Skipped {missing_count} row(s) without an FX rate.",)
            if missing_count
            else ()
        )
        return FXRateHistory(
            source_currency=source,
            target_currency=target,
            bars=tuple(bars),
            source="Yahoo Finance",
            fetched_at=datetime.now(timezone.utc),
            warnings=warnings,
        )

    def _get_history_frame(
        self,
        symbol: str,
        *,
        period: str,
        interval: str,
    ) -> pd.DataFrame:
        """Download a price frame, retrying transient failures.

        Yahoo sometimes returns an empty frame or raises for a valid ticker for a
        moment (a ticker that failed once can work on the next call), so empty
        results and provider exceptions are retried with a growing delay. Nothing
        is substituted: if every attempt fails, the error says how many were made
        and whether the provider answered with no data or with an error.
        """
        started = time.perf_counter()
        kind = "fx_history" if symbol.endswith("=X") else "price_history"
        last_error: Exception | None = None
        for attempt in range(1, self._attempts + 1):
            if attempt > 1:
                self._sleep(self._retry_delay * (attempt - 1))
            try:
                frame = self._ticker_factory(symbol).history(
                    period=period,
                    interval=interval,
                    auto_adjust=False,
                )
            except ValueError:
                raise
            except Exception as error:  # yfinance and requests raise many unrelated types
                last_error = error
                continue
            if not frame.empty:
                if self._timing:
                    self._timing.record_data_request(
                        kind=kind, identifier=symbol, from_cache=False,
                        attempts=attempt, start_perf=started,
                    )
                return frame
            last_error = None
        if self._timing:
            self._timing.record_data_request(
                kind=kind, identifier=symbol, from_cache=False,
                attempts=self._attempts, start_perf=started,
                error=type(last_error).__name__ if last_error else "MarketDataUnavailable",
            )
        if last_error is not None:
            raise MarketDataError(
                f"Yahoo Finance request for {symbol!r} failed after {self._attempts} attempt(s) "
                f"({type(last_error).__name__}: {last_error}); this looks like a temporary "
                "service problem, so retrying later may work."
            ) from last_error
        raise MarketDataUnavailable(
            f"Yahoo Finance returned no price history for {symbol!r} in {self._attempts} attempt(s); "
            "the ticker may be invalid, delisted or temporarily unavailable. No data was substituted."
        )


def current_fx_rates_to_base(
    histories: Mapping[str, FXRateHistory],
    *,
    base_currency: str,
) -> dict[str, Decimal]:
    """Convert FX histories into rates accepted by portfolio valuation."""
    base = _normalize_currency_code(base_currency)
    rates = {base: Decimal("1")}
    for currency, history in histories.items():
        source = _normalize_currency_code(currency)
        if source == base:
            raise ValueError(f"Do not provide an FX history for base currency {base}.")
        if source in rates:
            raise ValueError(f"Duplicate FX history for {source}.")
        if history.source_currency != source or history.target_currency != base:
            raise ValueError(
                f"FX history for {source} must contain rates from {source} to {base}."
            )
        if not history.bars:
            raise MarketDataUnavailable(f"FX history for {source}/{base} is empty.")
        rates[source] = Decimal(str(history.latest.rate))
    return rates


def dated_fx_rates_to_base(
    histories: Mapping[str, FXRateHistory],
    *,
    base_currency: str,
) -> dict[str, dict[date, Decimal]]:
    """Convert FX histories into dated rates accepted by portfolio risk analysis."""
    base = _normalize_currency_code(base_currency)
    rates: dict[str, dict[date, Decimal]] = {}
    for currency, history in histories.items():
        source = _normalize_currency_code(currency)
        if source == base:
            raise ValueError(f"Do not provide an FX history for base currency {base}.")
        if source in rates:
            raise ValueError(f"Duplicate FX history for {source}.")
        if history.source_currency != source or history.target_currency != base:
            raise ValueError(
                f"FX history for {source} must contain rates from {source} to {base}."
            )
        if not history.bars:
            raise MarketDataUnavailable(f"FX history for {source}/{base} is empty.")
        rates[source] = {
            bar.date: Decimal(str(bar.rate))
            for bar in history.bars
        }
    return rates


def _normalize_currency_code(currency: str) -> str:
    normalized = currency.strip().upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise ValueError(f"Invalid currency code: {currency!r}.")
    return normalized


def _parse_price(
    value: object,
    *,
    symbol: str,
    field: str,
) -> float | None:
    if pd.isna(value):
        return None

    try:
        price = float(value)
    except (TypeError, ValueError) as error:
        raise MarketDataError(
            f"Yahoo Finance returned a non-numeric {field} value for {symbol!r}."
        ) from error

    if not math.isfinite(price) or price <= 0:
        raise MarketDataError(
            f"Yahoo Finance returned an invalid {field} value for {symbol!r}."
        )
    return price


def _to_date(value: object, *, symbol: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    to_pydatetime = getattr(value, "to_pydatetime", None)
    if callable(to_pydatetime):
        converted = to_pydatetime()
        if isinstance(converted, datetime):
            return converted.date()

    raise MarketDataError(
        f"Yahoo Finance returned an invalid date index for {symbol!r}."
    )
