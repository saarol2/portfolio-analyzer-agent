"""Provider-neutral company fundamentals and Yahoo Finance normalization."""

import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Callable, Literal, Mapping, Protocol

FundamentalMetricName = Literal[
    "market_cap",
    "revenue_ttm",
    "operating_income_ttm",
    "net_income_ttm",
    "trailing_eps",
    "forward_eps",
    "trailing_pe",
    "forward_pe",
    "total_cash",
    "total_debt",
    "free_cash_flow_ttm",
    "dividend_yield",
]
FundamentalPeriod = Literal[
    "current",
    "trailing_12_months",
    "most_recent_quarter",
    "forward",
]
FundamentalUnit = Literal["currency", "currency_per_share", "ratio", "fraction"]


@dataclass(frozen=True)
class FundamentalMetric:
    name: FundamentalMetricName
    value: Decimal | None
    unit: FundamentalUnit
    currency: str | None
    period: FundamentalPeriod
    period_end: date | None
    source_field: str


@dataclass(frozen=True)
class CompanyFundamentals:
    provider_symbol: str
    company_name: str | None
    sector: str | None
    industry: str | None
    quote_currency: str | None
    financial_currency: str | None
    metrics: Mapping[FundamentalMetricName, FundamentalMetric]
    source: str
    fetched_at: datetime
    business_summary: str | None = None
    website: str | None = None
    warnings: tuple[str, ...] = ()


class FundamentalsProvider(Protocol):
    def get_company_fundamentals(
        self,
        provider_symbol: str,
    ) -> CompanyFundamentals:
        """Return normalized fundamentals for a provider-resolved symbol."""


class FundamentalsError(RuntimeError):
    """Raised when a provider returns unusable company fundamentals."""


class FundamentalsUnavailable(FundamentalsError):
    """Raised when no fundamentals are available for the requested company."""


class _YahooInfoTicker(Protocol):
    def get_info(self) -> dict[str, object]: ...


class YahooFinanceFundamentalsProvider:
    """Fetch selected company metrics from yfinance's Yahoo info response."""

    def __init__(
        self,
        ticker_factory: Callable[[str], _YahooInfoTicker] | None = None,
    ) -> None:
        if ticker_factory is None:
            import yfinance

            ticker_factory = yfinance.Ticker
        self._ticker_factory = ticker_factory

    def get_company_fundamentals(
        self,
        provider_symbol: str,
    ) -> CompanyFundamentals:
        symbol = provider_symbol.strip()
        if not symbol:
            raise ValueError("A Yahoo Finance symbol is required.")

        info = self._ticker_factory(symbol).get_info()
        if not isinstance(info, dict) or not info:
            raise FundamentalsUnavailable(
                f"Yahoo Finance returned no company fundamentals for {symbol!r}."
            )

        warnings: list[str] = []
        financial_currency = _optional_text(info.get("financialCurrency"))
        quote_currency = _optional_text(info.get("currency")) or financial_currency
        if financial_currency is None:
            warnings.append("Yahoo Finance did not provide a financial currency.")

        period_end = _parse_yahoo_date(info.get("mostRecentQuarter"))
        if period_end is None:
            warnings.append(
                "Yahoo Finance did not provide a usable mostRecentQuarter date."
            )

        metric_specs: tuple[
            tuple[
                FundamentalMetricName,
                tuple[str, ...],
                FundamentalUnit,
                FundamentalPeriod,
            ],
            ...,
        ] = (
            ("market_cap", ("marketCap",), "currency", "current"),
            ("revenue_ttm", ("totalRevenue",), "currency", "trailing_12_months"),
            (
                "operating_income_ttm",
                ("operatingIncome",),
                "currency",
                "trailing_12_months",
            ),
            (
                "net_income_ttm",
                ("netIncomeToCommon", "netIncome"),
                "currency",
                "trailing_12_months",
            ),
            ("trailing_eps", ("trailingEps",), "currency_per_share", "trailing_12_months"),
            ("forward_eps", ("forwardEps",), "currency_per_share", "forward"),
            ("trailing_pe", ("trailingPE",), "ratio", "trailing_12_months"),
            ("forward_pe", ("forwardPE",), "ratio", "forward"),
            ("total_cash", ("totalCash",), "currency", "most_recent_quarter"),
            ("total_debt", ("totalDebt",), "currency", "most_recent_quarter"),
            (
                "free_cash_flow_ttm",
                ("freeCashflow",),
                "currency",
                "trailing_12_months",
            ),
            ("dividend_yield", ("dividendYield",), "fraction", "current"),
        )
        metrics: dict[FundamentalMetricName, FundamentalMetric] = {}
        for name, fields, unit, period in metric_specs:
            source_field = next(
                (field for field in fields if info.get(field) is not None),
                fields[0],
            )
            raw_value = info.get(source_field)
            value = _parse_metric_value(
                raw_value,
                symbol=symbol,
                field=source_field,
                warnings=warnings,
            )
            if name == "dividend_yield" and value is not None and value > 1:
                warnings.append(
                    f"Yahoo Finance returned dividendYield as {value} for "
                    f"{symbol!r}; interpreted it as a percentage and normalized "
                    "it to a fractional yield."
                )
                value /= Decimal("100")
            if raw_value is None:
                warnings.append(
                    f"Yahoo Finance did not provide {source_field} for {symbol}."
                )
            metrics[name] = FundamentalMetric(
                name=name,
                value=value,
                unit=unit,
                currency=(
                    quote_currency
                    if name == "market_cap"
                    else financial_currency
                    if unit in ("currency", "currency_per_share")
                    else None
                ),
                period=period,
                period_end=(
                    period_end
                    if period in ("trailing_12_months", "most_recent_quarter")
                    else None
                ),
                source_field=source_field,
            )

        return CompanyFundamentals(
            provider_symbol=symbol,
            company_name=_optional_text(info.get("shortName"))
            or _optional_text(info.get("longName")),
            sector=_optional_text(info.get("sector")),
            industry=_optional_text(info.get("industry")),
            business_summary=_business_summary(info.get("longBusinessSummary")),
            website=_optional_text(info.get("website")),
            quote_currency=quote_currency,
            financial_currency=financial_currency,
            metrics=MappingProxyType(metrics),
            source="Yahoo Finance via yfinance",
            fetched_at=datetime.now(timezone.utc),
            warnings=tuple(warnings),
        )


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _business_summary(value: object) -> str | None:
    summary = _optional_text(value)
    if summary is None or len(summary) <= 1200:
        return summary
    return summary[:1197].rstrip() + "..."


def _parse_metric_value(
    value: object,
    *,
    symbol: str,
    field: str,
    warnings: list[str],
) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        warnings.append(
            f"Yahoo Finance returned a non-numeric {field} for {symbol!r}."
        )
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        warnings.append(
            f"Yahoo Finance returned a non-numeric {field} for {symbol!r}."
        )
        return None
    if not number.is_finite():
        warnings.append(
            f"Yahoo Finance returned a non-finite {field} for {symbol!r}."
        )
        return None
    return number


def _parse_yahoo_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None

    timestamp = value / 1000 if abs(value) >= 1_000_000_000_000 else value
    try:
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).date()
    except (OverflowError, OSError, ValueError):
        return None
