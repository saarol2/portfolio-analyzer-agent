"""Session-state schema shared by every agent and tool.

ADK copies this state into each specialist's nested session when the Portfolio
Manager calls it as a tool, and merges the specialist's state changes back.
Everything stored here is plain JSON-compatible data. The original portfolio
(``portfolio``) is written once when the conversation starts and is never
modified; hypothetical changes live only under ``scenarios``.
"""

import uuid
from decimal import Decimal
from typing import Any, Mapping

from ..portfolio import Portfolio, PortfolioHolding
from ..snapshot import HoldingKey

CONVERSATION_ID = "conversation_id"
PORTFOLIO = "portfolio"
PROVIDER_SYMBOLS = "provider_symbols"
BASE_CURRENCY = "base_currency"
SCENARIOS = "scenarios"
FINANCIAL_FINDINGS = "financial_findings"
NEWS_FINDINGS = "news_findings"
RISK_FINDINGS = "risk_findings"


def _holdings_to_json(portfolio: Portfolio) -> list[dict[str, str]]:
    return [
        {
            "symbol": h.symbol,
            "exchange": h.exchange,
            "quantity": str(h.quantity),
            "average_cost_per_share": str(h.average_cost_per_share),
            "currency": h.currency,
        }
        for h in portfolio.holdings
    ]


def _holdings_from_json(items: list[Mapping[str, str]]) -> Portfolio:
    return Portfolio(
        holdings=tuple(
            PortfolioHolding(
                symbol=i["symbol"],
                exchange=i["exchange"],
                quantity=Decimal(i["quantity"]),
                average_cost_per_share=Decimal(i["average_cost_per_share"]),
                currency=i["currency"],
            )
            for i in items
        )
    )


def initial_state(
    portfolio: Portfolio,
    provider_symbols: Mapping[HoldingKey, str],
    base_currency: str,
) -> dict[str, Any]:
    """State for a brand-new conversation; a fresh id isolates its cached data."""
    return {
        CONVERSATION_ID: uuid.uuid4().hex,
        PORTFOLIO: _holdings_to_json(portfolio),
        PROVIDER_SYMBOLS: {f"{s}|{e}": t for (s, e), t in provider_symbols.items()},
        BASE_CURRENCY: base_currency.upper(),
        SCENARIOS: {},
    }


def has_portfolio(state: Mapping[str, Any]) -> bool:
    return bool(state.get(PORTFOLIO))


def load_portfolio(state: Mapping[str, Any]) -> Portfolio:
    """The user's ORIGINAL portfolio."""
    return _holdings_from_json(state[PORTFOLIO])


def load_provider_symbols(state: Mapping[str, Any]) -> dict[HoldingKey, str]:
    result: dict[HoldingKey, str] = {}
    for key, ticker in state[PROVIDER_SYMBOLS].items():
        symbol, exchange = key.split("|", 1)
        result[(symbol, exchange)] = ticker
    return result


def save_scenario(
    state: Any, scenario_id: str, description: str, portfolio: Portfolio
) -> None:
    # Assign a new dict so ADK records the change in the event's state delta.
    scenarios = dict(state.get(SCENARIOS) or {})
    scenarios[scenario_id] = {
        "description": description,
        "holdings": _holdings_to_json(portfolio),
    }
    state[SCENARIOS] = scenarios


def load_scenario(state: Mapping[str, Any], scenario_id: str) -> tuple[str, Portfolio]:
    scenarios = state.get(SCENARIOS) or {}
    if scenario_id not in scenarios:
        known = ", ".join(scenarios) or "none"
        raise KeyError(f"Unknown scenario {scenario_id!r}. Known scenarios: {known}.")
    entry = scenarios[scenario_id]
    return entry["description"], _holdings_from_json(entry["holdings"])


def resolve_symbol(state: Mapping[str, Any], text: str) -> str:
    """Turn a CSV symbol ('NOVO-B') or Yahoo ticker into a Yahoo ticker.

    Anything that does not match a holding is passed through unchanged, so
    specialists can also look up competitors that are not in the portfolio.
    """
    wanted = text.strip().casefold()
    provider_symbols = load_provider_symbols(state) if has_portfolio(state) else {}
    for (symbol, _exchange), ticker in provider_symbols.items():
        if wanted in (symbol.casefold(), ticker.casefold()):
            return ticker
    return text.strip()


def holding_for_ticker(state: Mapping[str, Any], ticker: str) -> HoldingKey | None:
    for key, value in load_provider_symbols(state).items():
        if value.casefold() == ticker.casefold():
            return key
    return None


def describe_portfolio(state: Mapping[str, Any]) -> str:
    """Compact portfolio context injected into every agent's instruction."""
    if not has_portfolio(state):
        return "No portfolio is loaded."
    tickers = load_provider_symbols(state)
    lines = [f"Reporting currency: {state.get(BASE_CURRENCY, 'EUR')}.", "Portfolio holdings:"]
    for item in state[PORTFOLIO]:
        ticker = tickers.get((item["symbol"], item["exchange"]), "?")
        lines.append(
            f"- {item['symbol']} on {item['exchange']} (Yahoo ticker {ticker}): "
            f"{item['quantity']} shares, average cost "
            f"{item['average_cost_per_share']} {item['currency']}"
        )
    scenarios = state.get(SCENARIOS) or {}
    if scenarios:
        lines.append("Hypothetical scenarios (the real portfolio is unchanged):")
        lines.extend(f"- {sid}: {s['description']}" for sid, s in scenarios.items())
    return "\n".join(lines)
