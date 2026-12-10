"""Tools owned by the Risk Analyst: deterministic portfolio and scenario risk."""

from decimal import Decimal
from typing import Callable

from google.adk.tools import ToolContext

from ..analytics.benchmark import BenchmarkChartData, calculate_benchmark_comparison
from ..analytics.metrics import (
    PortfolioAnalyticsError,
    PortfolioRisk,
    PortfolioValuation,
    calculate_analysis,
    calculate_valuation,
)
from ..data.benchmarks import (
    PERIOD_DAYS,
    BenchmarkError,
    normalize_period,
    resolve_benchmark,
)
from ..data.fundamentals import FundamentalsError
from ..data.market_data import dated_fx_rates_to_base
from ..dates import format_period_fi
from ..data.service import (
    AnalysisDataUnavailable,
    BenchmarkDataUnavailable,
    MarketDataService,
)
from . import state as st

NOT_REPORTED = "Not reported"
ESTIMATE_NOTE = (
    "The portfolio figures are an ESTIMATE: today's holdings at today's "
    "weights applied to past prices. They are not the account's actual "
    "historical performance (purchases, sales and timing are not modelled), "
    "and past returns are not predictions."
)
HISTORICAL_ONLY = (
    "Historical observations only: these describe what happened in the period "
    "shown, using today's weights, and are not predictions of future risk or "
    "account performance."
)


def _num(value: Decimal | float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def _iso(value) -> str | None:
    return value.isoformat() if value else None


def build_risk_report(
    valuation: PortfolioValuation,
    risk: PortfolioRisk,
    sectors: dict[tuple[str, str], str],
    *,
    frequency: str,
    lookback: str,
) -> dict[str, object]:
    """Merge valuation and risk results into one JSON-compatible dictionary."""
    risk_by_key = {(h.symbol, h.exchange): h for h in risk.holdings}
    holdings = []
    sector_weights: dict[str, Decimal] = {}
    for holding in valuation.holdings:
        key = (holding.symbol, holding.exchange)
        sector = sectors.get(key, NOT_REPORTED)
        sector_weights[sector] = sector_weights.get(sector, Decimal("0")) + holding.allocation_percent
        r = risk_by_key[key]
        holdings.append(
            {
                "symbol": holding.symbol,
                "exchange": holding.exchange,
                "currency": holding.currency,
                "sector": sector,
                "quantity": str(holding.quantity),
                "weight_percent": _num(holding.allocation_percent),
                "market_value_base": _num(holding.market_value_base),
                "annualized_volatility_percent": _num(r.annualized_volatility_percent),
                "maximum_drawdown_percent": _num(r.maximum_drawdown_percent),
                "history_start": _iso(r.start_date),
                "history_end": _iso(r.end_date),
                "return_observations": r.observations,
            }
        )
    holdings.sort(key=lambda h: -(h["weight_percent"] or 0))
    hhi = float(valuation.concentration_hhi)
    return {
        "base_currency": valuation.base_currency,
        "total_market_value_base": _num(valuation.total_market_value_base),
        "holdings": holdings,
        "currency_allocations": [
            {"currency": a.currency, "weight_percent": _num(a.allocation_percent)}
            for a in valuation.currency_allocations
        ],
        "sector_allocations": [
            {"sector": s, "weight_percent": _num(w)}
            for s, w in sorted(sector_weights.items(), key=lambda i: -i[1])
        ],
        "concentration": {
            "hhi": round(hhi, 4),
            "effective_number_of_holdings": round(1 / hhi, 2) if hhi else None,
            "largest_holding": holdings[0]["symbol"],
            "largest_weight_percent": holdings[0]["weight_percent"],
        },
        "portfolio_risk": {
            "annualized_volatility_percent": _num(risk.annualized_volatility_percent),
            "maximum_drawdown_percent": _num(risk.maximum_drawdown_percent),
            "history_start": _iso(risk.start_date),
            "history_end": _iso(risk.end_date),
            "return_observations": risk.observations,
            "methodology": risk.methodology,
        },
        "correlations": [
            {
                "pair": f"{c.first_symbol}/{c.second_symbol}",
                "correlation": _num(c.correlation, 3),
                "history_start": _iso(c.start_date),
                "history_end": _iso(c.end_date),
                "return_observations": c.observations,
            }
            for c in risk.correlations
        ],
        "history": {"frequency": frequency, "requested_lookback": lookback, "note": HISTORICAL_ONLY},
        "warnings": list(risk.warnings),
    }


def _delta(after: float | None, before: float | None) -> float | None:
    return None if after is None or before is None else round(after - before, 2)


def scenario_notes(before: dict, after: dict) -> list[str]:
    """Plain-language caveats for a before/after comparison, derived from the numbers."""
    b, a = before["portfolio_risk"], after["portfolio_risk"]
    notes = [HISTORICAL_ONLY]
    vol = _delta(a["annualized_volatility_percent"], b["annualized_volatility_percent"])
    drawdown = _delta(a["maximum_drawdown_percent"], b["maximum_drawdown_percent"])
    # Drawdown is negative, so a same-sign change means one metric improved
    # while the other worsened.
    if vol and drawdown and vol * drawdown > 0:
        notes.append(
            "Volatility and maximum drawdown moved in opposite directions. They "
            "measure different things: volatility is the typical size of daily "
            "moves across the whole period, while maximum drawdown is the single "
            "largest peak-to-trough fall within it. A mix can have calmer days "
            "yet one deeper decline."
        )
    hhi = after["concentration"]["hhi"] - before["concentration"]["hhi"]
    if vol is not None and (hhi > 0) == (vol < 0) and hhi != 0 and vol != 0:
        notes.append(
            "Concentration (HHI) and volatility moved in opposite directions: "
            "volatility depends on which holdings are held and how they move "
            "together, not only on how evenly the weights are spread."
        )
    return notes


def make_risk_tools(data: MarketDataService) -> list[Callable]:
    def _analyze(
        tool_context: ToolContext, scenario_id: str
    ) -> tuple[dict[str, object], dict[str, object], str | None]:
        """Return (report, snapshot retrieval metadata, scenario description)."""
        state = tool_context.state
        conversation_id = state[st.CONVERSATION_ID]
        original = st.load_portfolio(state)
        provider_symbols = st.load_provider_symbols(state)
        snapshot = data.get_snapshot(
            conversation_id, original, provider_symbols, state[st.BASE_CURRENCY]
        )
        description = None
        portfolio = original
        if scenario_id:
            description, portfolio = st.load_scenario(state, scenario_id)

        sectors: dict[tuple[str, str], str] = {}
        gaps: list[str] = []
        for holding in portfolio.holdings:
            key = (holding.symbol, holding.exchange)
            try:
                company = data.get_fundamentals(conversation_id, provider_symbols[key]).value
            except FundamentalsError as error:
                gaps.append(f"Sector unavailable for {holding.symbol}: {error}")
                sectors[key] = NOT_REPORTED
                continue
            sectors[key] = company.sector or NOT_REPORTED
            if company.sector is None:
                gaps.append(f"Yahoo Finance did not report a sector for {holding.symbol}.")
        valuation, risk = calculate_analysis(portfolio, snapshot.value)
        report = build_risk_report(
            valuation, risk, sectors, frequency=data.interval, lookback=data.period
        )
        report["data_gaps"] = gaps + [f"Price data: {w}" for w in snapshot.value.warnings]
        return report, snapshot.metadata(), description

    def _error(error: Exception) -> dict:
        return {"status": "error", "message": str(error)}

    def get_portfolio_risk(scenario_id: str, tool_context: ToolContext) -> dict:
        """Calculate allocation, concentration and historical risk metrics.

        Everything is calculated in Python from daily prices: each holding's
        weight, sector, currency, annualized volatility and maximum drawdown;
        portfolio volatility and drawdown (today's weights applied to past
        returns); currency and sector allocation; concentration (HHI, effective
        number of holdings, largest holding); and pairwise correlations. Each
        metric carries its history_start/history_end dates and observation
        count; `history` gives the data frequency; `data_retrieval.retrieved_at`
        is when prices were downloaded. All of it is historical, not a forecast.

        Args:
            scenario_id: A hypothetical scenario id such as "s1", or an empty
                string for the user's real portfolio.
        """
        try:
            report, retrieval, description = _analyze(tool_context, scenario_id)
        except (AnalysisDataUnavailable, PortfolioAnalyticsError) as error:
            return _error(error)
        return {
            "status": "ok",
            "portfolio": "scenario: " + description if description else "original",
            "report": report,
            "data_retrieval": retrieval,
        }

    def compare_scenario_risk(scenario_id: str, tool_context: ToolContext) -> dict:
        """Compare the real portfolio with a hypothetical scenario.

        Returns the full risk report for both ("before" is the real portfolio,
        "after" is the scenario), calculated differences in volatility,
        drawdown, concentration and every holding weight, and
        `interpretation_notes` that must be passed on to the user.

        Args:
            scenario_id: Scenario id created by the Portfolio Manager, e.g. "s1".
        """
        try:
            before, retrieval, _ = _analyze(tool_context, "")
            after, _, description = _analyze(tool_context, scenario_id)
        except (AnalysisDataUnavailable, PortfolioAnalyticsError) as error:
            return _error(error)
        b_risk, a_risk = before["portfolio_risk"], after["portfolio_risk"]
        b_conc, a_conc = before["concentration"], after["concentration"]
        weights_before = {h["symbol"]: h["weight_percent"] for h in before["holdings"]}
        weights_after = {h["symbol"]: h["weight_percent"] for h in after["holdings"]}
        return {
            "status": "ok",
            "scenario": description,
            "before": before,
            "after": after,
            "differences_after_minus_before": {
                "annualized_volatility_percent": _delta(
                    a_risk["annualized_volatility_percent"], b_risk["annualized_volatility_percent"]
                ),
                "maximum_drawdown_percent": _delta(
                    a_risk["maximum_drawdown_percent"], b_risk["maximum_drawdown_percent"]
                ),
                "hhi": round(a_conc["hhi"] - b_conc["hhi"], 4),
                "effective_number_of_holdings": _delta(
                    a_conc["effective_number_of_holdings"], b_conc["effective_number_of_holdings"]
                ),
                "weight_percent_by_holding": {
                    symbol: _delta(weights_after.get(symbol, 0.0), weights_before.get(symbol, 0.0))
                    for symbol in sorted(set(weights_before) | set(weights_after))
                },
            },
            "interpretation_notes": scenario_notes(before, after),
            "data_retrieval": retrieval,
        }

    def compare_to_benchmark(
        benchmark: str, period: str, tool_context: ToolContext
    ) -> dict:
        """Compare the portfolio with a market benchmark over one period.

        Everything is calculated in Python in the portfolio's base currency
        (benchmark prices are converted with dated FX) on the dates shared by
        every holding and the benchmark. The portfolio side is an ESTIMATE from
        today's holdings at today's weights, not actual account performance.
        Returns cumulative return, benchmark-relative return (portfolio minus
        benchmark, in percentage points), annualized volatility and maximum
        drawdown for both, the exact period used, the benchmark's return basis
        (total return or price only), and warnings that must be passed on.

        Args:
            benchmark: One of "sp500" (S&P 500), "nasdaq100" (Nasdaq-100),
                "msci_world" (MSCI World), "msci_europe" (MSCI Europe),
                "omxh25" (OMX Helsinki 25, price index only) or
                "omx_helsinki_gi" (OMX Helsinki all-share, total return).
                Names and Yahoo tickers are also accepted.
            period: One of "1mo", "3mo", "6mo", "1y" or "5y".
        """
        state = tool_context.state
        try:
            chosen = resolve_benchmark(benchmark)
            lookback = normalize_period(period)
            conversation_id = state[st.CONVERSATION_ID]
            base_currency = state[st.BASE_CURRENCY]
            snapshot = data.get_snapshot(
                conversation_id,
                st.load_portfolio(state),
                st.load_provider_symbols(state),
                base_currency,
                period=lookback,
            )
            benchmark_data = data.get_benchmark_data(
                conversation_id, chosen, base_currency, lookback
            )
            snap = snapshot.value
            valuation = calculate_valuation(
                snap.portfolio,
                snap.price_histories,
                snap.current_fx_rates_to_base,
                base_currency=snap.base_currency,
            )
            fx_history = benchmark_data.value.fx_history
            comparison = calculate_benchmark_comparison(
                snap.portfolio,
                valuation,
                snap.price_histories,
                snap.dated_fx_rates_to_base,
                benchmark_data.value.price_history,
                chosen.currency,
                (
                    dated_fx_rates_to_base(
                        {chosen.currency: fx_history}, base_currency=snap.base_currency
                    )[chosen.currency]
                    if fx_history
                    else None
                ),
                period_days=PERIOD_DAYS[lookback],
            )
        except (
            BenchmarkError,
            AnalysisDataUnavailable,
            BenchmarkDataUnavailable,
            PortfolioAnalyticsError,
        ) as error:
            return _error(error)

        data.add_chart_data(
            conversation_id,
            BenchmarkChartData(
                benchmark_name=chosen.name,
                benchmark_symbol=chosen.symbol,
                total_return=chosen.total_return,
                period=lookback,
                base_currency=comparison.base_currency,
                series=comparison.series,
            ),
        )
        warnings = list(comparison.warnings)
        if not chosen.total_return:
            warnings.append(
                f"{chosen.name} is a price index and excludes dividends, while "
                "the portfolio estimate includes them (dividend-adjusted "
                "prices), so the relative return flatters the portfolio by "
                "roughly the benchmark's dividend yield. Use a total-return "
                "benchmark for a like-for-like comparison."
            )
        warnings += [f"Price data: {w}" for w in snap.warnings]
        warnings += [f"Benchmark data: {w}" for w in benchmark_data.value.price_history.warnings]

        def series(result) -> dict[str, float | None]:
            return {
                "cumulative_return_percent": _num(result.cumulative_return_percent),
                "annualized_volatility_percent": _num(result.annualized_volatility_percent),
                "maximum_drawdown_percent": _num(result.maximum_drawdown_percent),
            }

        return {
            "status": "ok",
            "base_currency": comparison.base_currency,
            "benchmark": {
                "key": chosen.key,
                "name": chosen.name,
                "yahoo_symbol": chosen.symbol,
                "quote_currency": chosen.currency,
                "return_basis": "total return (dividends reinvested)"
                if chosen.total_return
                else "price return only (excludes dividends)",
                "description": chosen.description,
            },
            "requested_period": lookback,
            "comparison_period": {
                "start": _iso(comparison.start_date),
                "end": _iso(comparison.end_date),
                # Quote this, exactly, when giving the period.
                "display": format_period_fi(comparison.start_date, comparison.end_date),
                "trading_days": comparison.trading_days,
                "return_observations": comparison.observations,
                "frequency": data.interval,
            },
            "chart": "A chart of the rebased performance and drawdown is drawn "
            "and shown to the user by the application; do not describe values "
            "from it.",
            "portfolio_estimate": series(comparison.portfolio),
            "benchmark_result": series(comparison.benchmark),
            "relative_return_percentage_points": _num(
                comparison.relative_return_percentage_points
            ),
            "methodology": comparison.methodology,
            "note": ESTIMATE_NOTE,
            "warnings": warnings,
            "data_retrieval": {
                "portfolio_prices": snapshot.metadata(),
                "benchmark_prices": benchmark_data.metadata(),
            },
        }

    return [get_portfolio_risk, compare_scenario_risk, compare_to_benchmark]
