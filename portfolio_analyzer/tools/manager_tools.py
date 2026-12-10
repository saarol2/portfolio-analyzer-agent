"""Tools owned by the Portfolio Manager: portfolio inspection and scenarios."""

from decimal import Decimal, InvalidOperation
from dataclasses import replace
from typing import Callable

from google.adk.tools import ToolContext

from ..analytics.metrics import PortfolioAnalyticsError, calculate_valuation
from ..data.portfolio import Portfolio
from ..data.service import AnalysisDataUnavailable, MarketDataService
from . import state as st

ACTIONS = ("set_quantity", "change_percent", "remove")
PRICE_ACTION = "price_change_percent"


def apply_changes(
    portfolio: Portfolio, changes: list[dict[str, str]]
) -> Portfolio:
    """Return a NEW portfolio with the changes applied; the input is untouched."""
    holdings = {h.symbol.casefold(): h for h in portfolio.holdings}
    updated = dict(holdings)
    touched: set[str] = set()
    for change in changes:
        name = change.get("symbol", "")
        symbol = name.strip().casefold()
        action = change.get("action", "").strip()
        if symbol not in holdings:
            raise ValueError(
                f"{name!r} is not a holding. Holdings: "
                + ", ".join(h.symbol for h in portfolio.holdings)
                + "."
            )
        if symbol in touched:
            raise ValueError(f"{name} is changed more than once.")
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action!r}; use one of {ACTIONS}.")
        touched.add(symbol)
        if action == "remove":
            del updated[symbol]
            continue
        try:
            value = Decimal(str(change.get("value", "")).strip())
        except InvalidOperation:
            raise ValueError(f"Invalid value {change.get('value')!r} for {name}.")
        current = holdings[symbol]
        quantity = (
            value
            if action == "set_quantity"
            else current.quantity * (Decimal(100) + value) / Decimal(100)
        )
        if quantity <= 0:
            raise ValueError(
                f"{name} would end with a non-positive quantity; "
                "use the 'remove' action instead."
            )
        updated[symbol] = replace(current, quantity=quantity)
    result = tuple(
        updated[h.symbol.casefold()]
        for h in portfolio.holdings
        if h.symbol.casefold() in updated
    )
    if not result:
        raise ValueError("A scenario must keep at least one holding.")
    return Portfolio(holdings=result)


def apply_scenario(
    portfolio: Portfolio,
    changes: list[dict[str, str]],
    base_price_changes: dict[str, Decimal] | None = None,
) -> tuple[Portfolio, dict[str, Decimal]]:
    """Apply quantity changes and assumed price moves to ``portfolio`` (a scenario or the real
    portfolio) and return the new portfolio plus the price moves in effect.

    Price moves are instantaneous percentages applied to the latest close; a new move for a stock
    replaces its earlier one. Everything not mentioned in ``changes`` is retained."""
    price_changes = [c for c in changes if c.get("action", "").strip() == PRICE_ACTION]
    quantity_changes = [c for c in changes if c.get("action", "").strip() != PRICE_ACTION]
    result = apply_changes(portfolio, quantity_changes) if quantity_changes else portfolio
    names = {h.symbol.casefold(): h.symbol for h in result.holdings}
    shocks = {k: v for k, v in (base_price_changes or {}).items() if k.casefold() in names}
    seen: set[str] = set()
    for change in price_changes:
        name = change.get("symbol", "")
        key = name.strip().casefold()
        if key not in names:
            raise ValueError(
                f"{name!r} is not a holding in this scenario. Holdings: "
                + ", ".join(h.symbol for h in result.holdings) + "."
            )
        if key in seen:
            raise ValueError(f"{name} has more than one price change.")
        seen.add(key)
        try:
            value = Decimal(str(change.get("value", "")).strip())
        except InvalidOperation:
            raise ValueError(f"Invalid value {change.get('value')!r} for {name}.")
        if not value.is_finite() or value <= Decimal(-100):
            raise ValueError(f"A price change of {value}% for {name} is not possible (must be above -100).")
        shocks[names[key]] = value
    return result, shocks


def make_manager_tools(data: MarketDataService) -> list[Callable]:
    def get_portfolio_valuation(tool_context: ToolContext) -> dict:
        """Calculate current portfolio market value without running risk analysis.

        Uses each holding's latest daily close and current FX rate to the
        portfolio base currency. Returns the total and per-holding values.
        """
        state = tool_context.state
        if not st.has_portfolio(state):
            return {"status": "error", "message": "No portfolio is loaded."}
        try:
            snapshot = data.get_snapshot(
                state[st.CONVERSATION_ID],
                st.load_portfolio(state),
                st.load_provider_symbols(state),
                state[st.BASE_CURRENCY],
            )
            valuation = calculate_valuation(
                snapshot.value.portfolio,
                snapshot.value.price_histories,
                snapshot.value.current_fx_rates_to_base,
                base_currency=snapshot.value.base_currency,
            )
        except (AnalysisDataUnavailable, PortfolioAnalyticsError) as error:
            return {"status": "error", "message": str(error)}
        return {
            "status": "ok",
            "base_currency": valuation.base_currency,
            "total_market_value_base": round(
                float(valuation.total_market_value_base), 2
            ),
            "valuation_note": (
                "Point-in-time market value of the listed share quantities at "
                "the latest daily closes. Excludes dividends and cash balances; "
                "this is not total return."
            ),
            "holdings": [
                {
                    "symbol": holding.symbol,
                    "exchange": holding.exchange,
                    "quantity": str(holding.quantity),
                    "currency": holding.currency,
                    "latest_close_local": round(
                        float(holding.latest_close_local), 4
                    ),
                    "market_value_local": round(
                        float(holding.market_value_local), 2
                    ),
                    "market_value_base": round(
                        float(holding.market_value_base), 2
                    ),
                    "price_date": snapshot.value.price_histories[
                        (holding.symbol, holding.exchange)
                    ].latest.date.isoformat(),
                }
                for holding in valuation.holdings
            ],
            "data_retrieval": snapshot.metadata(),
            "warnings": list(snapshot.value.warnings),
        }

    def get_portfolio_overview(tool_context: ToolContext) -> dict:
        """Show the loaded portfolio, hypothetical scenarios and saved findings.

        This is the user's real, unmodified portfolio as loaded from the CSV
        (quantities and average cost only; no market data is fetched).
        """
        state = tool_context.state
        if not st.has_portfolio(state):
            return {"status": "error", "message": "No portfolio is loaded."}
        return {
            "status": "ok",
            "base_currency": state[st.BASE_CURRENCY],
            "holdings": state[st.PORTFOLIO],
            "scenarios": {
                sid: s["description"] for sid, s in (state.get(st.SCENARIOS) or {}).items()
            },
            "specialist_findings_available": {
                "financial": bool(state.get(st.FINANCIAL_FINDINGS)),
                "news": bool(state.get(st.NEWS_FINDINGS)),
                "risk": bool(state.get(st.RISK_FINDINGS)),
            },
        }

    def create_scenario(
        description: str,
        changes: list[dict[str, str]],
        tool_context: ToolContext,
        base_scenario_id: str = "",
    ) -> dict:
        """Create a hypothetical portfolio without changing the real one.

        Only EXISTING holdings can be modified; new holdings cannot be added.
        For a follow-up that changes one assumption ("what if AMZN fell 30%
        instead?") pass the earlier scenario's id as `base_scenario_id`: every
        assumption of that scenario is kept and only the stocks named in
        `changes` are updated. Without a base the scenario starts from the real
        portfolio. Afterwards ask the Risk Analyst to analyse or compare it by
        scenario id, and state ALL assumptions in effect (`assumptions`).

        Args:
            description: Short description of ALL assumptions, e.g. "AMZN -30%
                price, MSFT quantity halved".
            changes: Each change is a dict with string values: "symbol" (a
                portfolio symbol such as "AMZN"), "action" (one of
                "set_quantity", "change_percent", "remove", "price_change_percent")
                and "value" (new share count for set_quantity; signed percent
                such as "-50" for change_percent, which changes the NUMBER OF
                SHARES; omitted for remove; for price_change_percent an assumed
                instantaneous price move such as "-30" applied to the latest
                close, which changes market value and weights but not the share
                count; a new price move for a stock replaces its earlier one).
            base_scenario_id: Earlier scenario to build on, or "" to start from
                the real portfolio.
        """
        state = tool_context.state
        original = st.load_portfolio(state)
        try:
            if base_scenario_id:
                _, base = st.load_scenario(state, base_scenario_id)
                base_prices = st.load_scenario_price_changes(state, base_scenario_id)
            else:
                base, base_prices = original, {}
            scenario, price_changes = apply_scenario(base, changes, base_prices)
        except (ValueError, KeyError) as error:
            return {"status": "error", "message": str(error.args[0] if isinstance(error, KeyError) else error)}
        scenario_id = f"s{len(state.get(st.SCENARIOS) or {}) + 1}"
        st.save_scenario(state, scenario_id, description, scenario, price_changes)
        after = {h.symbol: h.quantity for h in scenario.holdings}
        quantity_changes = {
            h.symbol: {"before": str(h.quantity), "after": str(after.get(h.symbol, 0))}
            for h in original.holdings
            if after.get(h.symbol, Decimal(0)) != h.quantity
        }
        return {
            "status": "ok",
            "scenario_id": scenario_id,
            "description": description,
            "based_on": base_scenario_id or "the real portfolio",
            "assumptions": {
                "quantity_changes_vs_real_portfolio": quantity_changes,
                "assumed_instantaneous_price_changes_percent": {k: str(v) for k, v in price_changes.items()},
            },
            "quantity_changes": quantity_changes,
            "note": (
                "The real portfolio (holdings, quantities and average costs) is unchanged. A price change is an "
                "instantaneous hypothetical move: it changes current value and portfolio weights, not the share "
                "count or the historical returns. New holdings cannot be added to a scenario."
            ),
        }

    def refresh_market_data(tool_context: ToolContext) -> dict:
        """Discard cached market data so specialists retrieve fresh data.

        Call this when the user explicitly asks for current or updated data,
        before consulting the specialists.
        """
        removed = data.invalidate(tool_context.state[st.CONVERSATION_ID])
        return {"status": "ok", "cleared_cache_entries": removed}

    return [
        get_portfolio_valuation,
        get_portfolio_overview,
        create_scenario,
        refresh_market_data,
    ]
