"""Deterministic portfolio valuation and historical risk calculations."""

from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from math import isfinite, sqrt
from typing import Mapping

import numpy as np

from ..data.market_data import PriceHistory
from ..data.portfolio import Portfolio, PortfolioHolding
from ..data.snapshot import AnalysisSnapshot

HoldingKey = tuple[str, str]
FXRate = Decimal | float | int
ANNUAL_TRADING_DAYS = 252


@dataclass(frozen=True)
class HoldingValuation:
    symbol: str
    exchange: str
    currency: str
    quantity: Decimal
    latest_close_local: Decimal
    market_value_local: Decimal
    cost_basis_local: Decimal
    unrealized_gain_local: Decimal
    unrealized_gain_percent: Decimal | None
    market_value_base: Decimal
    allocation_percent: Decimal


@dataclass(frozen=True)
class CurrencyAllocation:
    currency: str
    market_value_base: Decimal
    allocation_percent: Decimal


@dataclass(frozen=True)
class PortfolioValuation:
    base_currency: str
    holdings: tuple[HoldingValuation, ...]
    total_market_value_base: Decimal
    currency_allocations: tuple[CurrencyAllocation, ...]
    concentration_hhi: Decimal


@dataclass(frozen=True)
class HoldingRisk:
    symbol: str
    exchange: str
    observations: int
    start_date: date | None
    end_date: date | None
    annualized_volatility_percent: float | None
    maximum_drawdown_percent: float | None


@dataclass(frozen=True)
class HoldingCorrelation:
    first_symbol: str
    second_symbol: str
    observations: int
    start_date: date | None
    end_date: date | None
    correlation: float | None


@dataclass(frozen=True)
class RiskContribution:
    """One holding's share of total portfolio risk, from the covariance of daily returns.

    contribution_to_volatility_percent adds up to the portfolio's annualized volatility;
    contribution_percent adds up to 100. A holding can contribute little even when its
    own volatility is high (low weight or low correlation with the rest), or a lot when
    it is large and moves with the rest of the portfolio."""

    symbol: str
    exchange: str
    weight_percent: float
    standalone_volatility_percent: float
    contribution_to_volatility_percent: float
    contribution_percent: float
    correlation_with_portfolio: float | None
    beta_to_portfolio: float


@dataclass(frozen=True)
class PortfolioRisk:
    base_currency: str
    methodology: str
    observations: int
    start_date: date | None
    end_date: date | None
    annualized_volatility_percent: float | None
    maximum_drawdown_percent: float | None
    holdings: tuple[HoldingRisk, ...]
    correlations: tuple[HoldingCorrelation, ...]
    warnings: tuple[str, ...]
    contributions: tuple[RiskContribution, ...] = ()
    contribution_dates: tuple[date | None, date | None] = (None, None)


class PortfolioAnalyticsError(ValueError):
    """Raised when required, non-derivable portfolio analytics inputs are absent."""


def calculate_valuation(
    portfolio: Portfolio,
    price_histories: Mapping[HoldingKey, PriceHistory],
    fx_rates_to_base: Mapping[str, FXRate],
    *,
    base_currency: str,
    price_changes_percent: Mapping[str, Decimal] | None = None,
) -> PortfolioValuation:
    """Value current holdings using each history's latest daily close.

    ``price_changes_percent`` (symbol -> percent) applies a hypothetical instantaneous
    price move to the latest close. It changes values and weights only; history is untouched."""
    shocks = {k.casefold(): v for k, v in (price_changes_percent or {}).items()}
    normalized_base = _normalize_currency(base_currency)
    required_keys = {_holding_key(holding) for holding in portfolio.holdings}
    missing_histories = sorted(required_keys - price_histories.keys())
    if missing_histories:
        formatted = ", ".join(f"{symbol}/{exchange}" for symbol, exchange in missing_histories)
        raise PortfolioAnalyticsError(f"Missing price history for: {formatted}.")

    normalized_rates = {
        _normalize_currency(currency): _positive_decimal(
            rate, name=f"FX rate for {currency}"
        )
        for currency, rate in fx_rates_to_base.items()
    }
    if normalized_rates.get(normalized_base) != Decimal("1"):
        raise PortfolioAnalyticsError(
            f"FX rates must include {normalized_base}=1 for the base currency."
        )

    valuations: list[HoldingValuation] = []
    for holding in portfolio.holdings:
        history = price_histories[_holding_key(holding)]
        if not history.bars:
            raise PortfolioAnalyticsError(
                f"Price history for {holding.symbol}/{holding.exchange} is empty."
            )
        rate = normalized_rates.get(holding.currency)
        if rate is None:
            raise PortfolioAnalyticsError(
                f"Missing FX rate from {holding.currency} to {normalized_base}."
            )

        latest_close = _positive_decimal(
            history.latest.close,
            name=f"Latest close for {holding.symbol}",
        )
        if holding.symbol.casefold() in shocks:
            latest_close = _positive_decimal(
                latest_close * (Decimal(100) + Decimal(str(shocks[holding.symbol.casefold()]))) / Decimal(100),
                name=f"Assumed price for {holding.symbol}",
            )
        market_value_local = latest_close * holding.quantity
        cost_basis_local = holding.average_cost_per_share * holding.quantity
        unrealized_gain_local = market_value_local - cost_basis_local
        unrealized_gain_percent = (
            unrealized_gain_local / cost_basis_local * Decimal("100")
            if cost_basis_local
            else None
        )
        market_value_base = market_value_local * rate

        valuations.append(
            HoldingValuation(
                symbol=holding.symbol,
                exchange=holding.exchange,
                currency=holding.currency,
                quantity=holding.quantity,
                latest_close_local=latest_close,
                market_value_local=market_value_local,
                cost_basis_local=cost_basis_local,
                unrealized_gain_local=unrealized_gain_local,
                unrealized_gain_percent=unrealized_gain_percent,
                market_value_base=market_value_base,
                allocation_percent=Decimal("0"),
            )
        )

    total_value = sum(
        (holding.market_value_base for holding in valuations),
        start=Decimal("0"),
    )
    if total_value <= 0:
        raise PortfolioAnalyticsError("Total portfolio market value must be positive.")

    valuations = [
        replace(
            holding,
            allocation_percent=(
                holding.market_value_base / total_value * Decimal("100")
            ),
        )
        for holding in valuations
    ]

    currency_values: dict[str, Decimal] = {}
    for holding in valuations:
        currency_values[holding.currency] = (
            currency_values.get(holding.currency, Decimal("0"))
            + holding.market_value_base
        )
    currency_allocations = tuple(
        CurrencyAllocation(
            currency=currency,
            market_value_base=value,
            allocation_percent=value / total_value * Decimal("100"),
        )
        for currency, value in sorted(currency_values.items())
    )
    concentration_hhi = sum(
        (
            holding.market_value_base / total_value
        ) ** 2
        for holding in valuations
    )

    return PortfolioValuation(
        base_currency=normalized_base,
        holdings=tuple(valuations),
        total_market_value_base=total_value,
        currency_allocations=currency_allocations,
        concentration_hhi=concentration_hhi,
    )


def calculate_risk(
    portfolio: Portfolio,
    valuation: PortfolioValuation,
    price_histories: Mapping[HoldingKey, PriceHistory],
    fx_rates_by_date: Mapping[str, Mapping[date, FXRate]],
) -> PortfolioRisk:
    """Calculate risk from adjusted prices converted with dated FX rates.

    Portfolio-level returns use current market-value weights and dates shared by
    every holding. This is a current-holdings proxy, not historical account
    performance.
    """
    holdings_by_key = {_holding_key(holding): holding for holding in portfolio.holdings}
    valuations_by_key = {
        _holding_key(holding): holding for holding in valuation.holdings
    }
    if set(holdings_by_key) != set(valuations_by_key):
        raise PortfolioAnalyticsError(
            "Valuation holdings do not match the supplied portfolio."
        )

    base_currency = valuation.base_currency
    risk_prices: dict[HoldingKey, dict[date, float]] = {}
    holding_risks: list[HoldingRisk] = []
    warnings: list[str] = []

    for key, holding in holdings_by_key.items():
        history = price_histories.get(key)
        if history is None:
            raise PortfolioAnalyticsError(
                f"Missing price history for {holding.symbol}/{holding.exchange}."
            )
        daily_fx_rates = fx_rates_by_date.get(holding.currency)
        if holding.currency != base_currency and not daily_fx_rates:
            first_date = history.bars[0].date if history.bars else "unknown date"
            raise PortfolioAnalyticsError(
                f"Missing dated FX rate for {holding.currency} on {first_date}."
            )
        prices: dict[date, float] = {}
        missing_fx_dates: list[date] = []
        for bar in history.bars:
            if bar.adjusted_close is None:
                raise PortfolioAnalyticsError(
                    f"Missing adjusted close for {holding.symbol} on {bar.date}."
                )
            adjusted_close = _positive_float(
                bar.adjusted_close,
                name=f"Adjusted close for {holding.symbol} on {bar.date}",
            )
            if holding.currency == base_currency:
                fx_rate = 1.0
            else:
                if bar.date not in daily_fx_rates:
                    missing_fx_dates.append(bar.date)
                    continue
                fx_rate = _positive_float(
                    daily_fx_rates[bar.date],
                    name=f"FX rate for {holding.currency} on {bar.date}",
                )
            prices[bar.date] = adjusted_close * fx_rate

        if not prices:
            if missing_fx_dates:
                raise PortfolioAnalyticsError(
                    f"Missing dated FX rate for {holding.currency} on {missing_fx_dates[0]}."
                )
            raise PortfolioAnalyticsError(
                f"Price history for {holding.symbol}/{holding.exchange} is empty."
            )
        if missing_fx_dates:
            sample = ", ".join(d.isoformat() for d in missing_fx_dates[:3])
            suffix = ", ..." if len(missing_fx_dates) > 3 else ""
            warnings.append(
                f"Skipped {len(missing_fx_dates)} date(s) for {holding.symbol} without a matching "
                f"{holding.currency}/{base_currency} FX rate ({sample}{suffix})."
            )
        risk_prices[key] = prices
        returns = _returns(prices)
        holding_risks.append(
            HoldingRisk(
                symbol=holding.symbol,
                exchange=holding.exchange,
                observations=len(returns),
                start_date=min(prices),
                end_date=max(prices),
                annualized_volatility_percent=_annualized_volatility(returns),
                maximum_drawdown_percent=_maximum_drawdown(prices),
            )
        )
        if len(returns) < 2:
            warnings.append(
                f"Insufficient return observations to estimate volatility for "
                f"{holding.symbol}."
            )

    shared_dates = set.intersection(
        *(set(prices) for prices in risk_prices.values())
    )
    sorted_dates = sorted(shared_dates)
    portfolio_returns: list[float] = []
    if len(sorted_dates) >= 2:
        holding_weights = {
            key: float(
                valuations_by_key[key].market_value_base
                / valuation.total_market_value_base
            )
            for key in holdings_by_key
        }
        for previous_date, current_date in zip(sorted_dates, sorted_dates[1:]):
            daily_return = sum(
                holding_weights[key]
                * (risk_prices[key][current_date] / risk_prices[key][previous_date] - 1)
                for key in holdings_by_key
            )
            portfolio_returns.append(daily_return)
    else:
        warnings.append(
            "Insufficient shared price dates to estimate portfolio-level risk."
        )

    correlations = _calculate_correlations(holdings_by_key, risk_prices)
    contributions = _risk_contributions(holdings_by_key, valuations_by_key, valuation, risk_prices, sorted_dates, holding_risks)
    return PortfolioRisk(
        base_currency=base_currency,
        methodology=(
            "Current market-value weights applied to adjusted-close returns "
            "converted using dated FX rates."
        ),
        observations=len(portfolio_returns),
        start_date=sorted_dates[0] if sorted_dates else None,
        end_date=sorted_dates[-1] if sorted_dates else None,
        annualized_volatility_percent=_annualized_volatility(portfolio_returns),
        maximum_drawdown_percent=_maximum_drawdown_from_returns(portfolio_returns),
        holdings=tuple(holding_risks),
        correlations=correlations,
        warnings=tuple(warnings),
        contributions=contributions,
        contribution_dates=(sorted_dates[0], sorted_dates[-1]) if len(sorted_dates) >= 2 else (None, None),
    )


def _risk_contributions(
    holdings: Mapping[HoldingKey, PortfolioHolding],
    valuations: Mapping[HoldingKey, HoldingValuation],
    valuation: PortfolioValuation,
    prices: Mapping[HoldingKey, Mapping[date, float]],
    shared_dates: list[date],
    holding_risks: list[HoldingRisk],
) -> tuple[RiskContribution, ...]:
    """Each holding's contribution to portfolio variance (Euler allocation): w_i * (Sigma w)_i.

    Uses the covariance of daily returns over the dates every holding shares, so it
    accounts for correlations. Returns () if there is too little shared history."""
    if len(shared_dates) < 3:
        return ()
    keys = list(holdings)
    returns = np.array([
        [prices[key][current] / prices[key][previous] - 1 for key in keys]
        for previous, current in zip(shared_dates, shared_dates[1:])
    ])
    weights = np.array([float(valuations[key].market_value_base / valuation.total_market_value_base) for key in keys])
    covariance = np.atleast_2d(np.cov(returns, rowvar=False, ddof=1))
    variance = float(weights @ covariance @ weights)
    if not isfinite(variance) or variance <= 0:
        return ()
    marginal = covariance @ weights  # covariance of each holding with the portfolio
    sigma = sqrt(variance)
    annual = sqrt(ANNUAL_TRADING_DAYS) * 100
    standalone = {(r.symbol, r.exchange): r.annualized_volatility_percent for r in holding_risks}
    result = []
    for index, key in enumerate(keys):
        own = sqrt(float(covariance[index, index]))
        share = float(weights[index] * marginal[index])
        result.append(RiskContribution(
            symbol=holdings[key].symbol,
            exchange=holdings[key].exchange,
            weight_percent=float(weights[index] * 100),
            standalone_volatility_percent=standalone[key] if standalone[key] is not None else own * annual,
            contribution_to_volatility_percent=share / sigma * annual,
            contribution_percent=share / variance * 100,
            correlation_with_portfolio=float(marginal[index] / (own * sigma)) if own > 0 else None,
            beta_to_portfolio=float(marginal[index] / variance),
        ))
    return tuple(sorted(result, key=lambda c: -c.contribution_percent))


def _calculate_correlations(
    holdings: Mapping[HoldingKey, PortfolioHolding],
    prices: Mapping[HoldingKey, Mapping[date, float]],
) -> tuple[HoldingCorrelation, ...]:
    correlations: list[HoldingCorrelation] = []
    keys = list(holdings)
    for first_index, first_key in enumerate(keys):
        for second_key in keys[first_index + 1 :]:
            shared_dates = sorted(set(prices[first_key]) & set(prices[second_key]))
            paired_returns = [
                (
                    prices[first_key][current] / prices[first_key][previous] - 1,
                    prices[second_key][current] / prices[second_key][previous] - 1,
                )
                for previous, current in zip(shared_dates, shared_dates[1:])
            ]
            correlation: float | None = None
            if len(paired_returns) >= 2:
                first_returns, second_returns = zip(*paired_returns)
                if np.std(first_returns) > 0 and np.std(second_returns) > 0:
                    correlation = float(np.corrcoef(first_returns, second_returns)[0, 1])
            correlations.append(
                HoldingCorrelation(
                    first_symbol=holdings[first_key].symbol,
                    second_symbol=holdings[second_key].symbol,
                    observations=len(paired_returns),
                    start_date=shared_dates[0] if shared_dates else None,
                    end_date=shared_dates[-1] if shared_dates else None,
                    correlation=correlation,
                )
            )
    return tuple(correlations)


def _returns(prices: Mapping[date, float]) -> list[float]:
    ordered_prices = [prices[day] for day in sorted(prices)]
    return [
        current / previous - 1
        for previous, current in zip(ordered_prices, ordered_prices[1:])
    ]


def _annualized_volatility(returns: list[float]) -> float | None:
    if len(returns) < 2:
        return None
    return float(np.std(returns, ddof=1) * sqrt(ANNUAL_TRADING_DAYS) * 100)


def _maximum_drawdown(prices: Mapping[date, float]) -> float | None:
    ordered_prices = np.array([prices[day] for day in sorted(prices)], dtype=float)
    if len(ordered_prices) < 2:
        return None
    drawdowns = ordered_prices / np.maximum.accumulate(ordered_prices) - 1
    return float(np.min(drawdowns) * 100)


def _maximum_drawdown_from_returns(returns: list[float]) -> float | None:
    if not returns:
        return None
    cumulative = np.cumprod(1 + np.array(returns, dtype=float))
    growth = np.concatenate(([1.0], cumulative))
    drawdowns = growth / np.maximum.accumulate(growth) - 1
    return float(np.min(drawdowns) * 100)


def _holding_key(holding: PortfolioHolding) -> HoldingKey:
    return holding.symbol, holding.exchange


def _normalize_currency(currency: str) -> str:
    normalized = currency.strip().upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise PortfolioAnalyticsError(f"Invalid currency code: {currency!r}.")
    return normalized


def _positive_decimal(value: FXRate, *, name: str) -> Decimal:
    number = value if isinstance(value, Decimal) else Decimal(str(value))
    if not number.is_finite() or number <= 0:
        raise PortfolioAnalyticsError(f"{name} must be a positive finite number.")
    return number


def _positive_float(value: FXRate, *, name: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise PortfolioAnalyticsError(f"{name} must be a positive finite number.")
    return number


def calculate_analysis(
    portfolio: Portfolio,
    snapshot: AnalysisSnapshot,
    price_changes_percent: Mapping[str, Decimal] | None = None,
) -> tuple[PortfolioValuation, PortfolioRisk]:
    """Value and risk-score any portfolio (original or hypothetical) using the
    snapshot's price and FX data. The snapshot itself is never modified."""
    valuation = calculate_valuation(
        portfolio,
        snapshot.price_histories,
        snapshot.current_fx_rates_to_base,
        base_currency=snapshot.base_currency,
        price_changes_percent=price_changes_percent,
    )
    risk = calculate_risk(
        portfolio,
        valuation,
        snapshot.price_histories,
        snapshot.dated_fx_rates_to_base,
    )
    return valuation, risk
