"""Session-state schema shared by every agent and tool.

ADK copies this state into each specialist's nested session when the Portfolio
Manager calls it as a tool, and merges the specialist's state changes back.
Everything stored here is plain JSON-compatible data. The original portfolio
(``portfolio``) is written once when the conversation starts and is never
modified; hypothetical changes live only under ``scenarios``.
"""

import re
import uuid
from decimal import Decimal
from typing import Any, Mapping

from ..data.portfolio import Portfolio, PortfolioHolding
from ..data.snapshot import HoldingKey

CONVERSATION_ID = "conversation_id"
PORTFOLIO = "portfolio"
PROVIDER_SYMBOLS = "provider_symbols"
BASE_CURRENCY = "base_currency"
SCENARIOS = "scenarios"
FINANCIAL_FINDINGS = "financial_findings"
DETAILED_FINANCIAL_RESULTS = "detailed_financial_results"
NEWS_FINDINGS = "news_findings"
RISK_FINDINGS = "risk_findings"
# URLs that tools actually retrieved, per tool, so answers can be checked for
# links no tool ever returned. Separate keys avoid parallel branches overwriting
# each other's list.
NEWS_SOURCES = "sources_news"
RESEARCH_SOURCES = "sources_research"
RESEARCH_PASSAGES = "passages_research"  # url -> verbatim passages retrieved from it, to check quoted figures
SUMMARY_LOG = "summary_log"  # companies each financial analysis covered, for the summary table
RESEARCH_LOG = "research_log"  # one entry per research call: topic, label ceilings, supporting sources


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
    state: Any, scenario_id: str, description: str, portfolio: Portfolio,
    price_changes_percent: Mapping[str, Decimal] | None = None,
) -> None:
    # Assign a new dict so ADK records the change in the event's state delta.
    scenarios = dict(state.get(SCENARIOS) or {})
    scenarios[scenario_id] = {
        "description": description,
        "holdings": _holdings_to_json(portfolio),
        "price_changes_percent": {k: str(v) for k, v in (price_changes_percent or {}).items()},
    }
    state[SCENARIOS] = scenarios


def load_scenario(state: Mapping[str, Any], scenario_id: str) -> tuple[str, Portfolio]:
    scenarios = state.get(SCENARIOS) or {}
    if scenario_id not in scenarios:
        known = ", ".join(scenarios) or "none"
        raise KeyError(f"Unknown scenario {scenario_id!r}. Known scenarios: {known}.")
    entry = scenarios[scenario_id]
    return entry["description"], _holdings_from_json(entry["holdings"])


def load_scenario_price_changes(state: Mapping[str, Any], scenario_id: str) -> dict[str, Decimal]:
    """Assumed instantaneous price moves (percent, per symbol) stored with a scenario."""
    entry = (state.get(SCENARIOS) or {}).get(scenario_id) or {}
    return {k: Decimal(v) for k, v in (entry.get("price_changes_percent") or {}).items()}


def holding_ticker(state: Mapping[str, Any], text: str) -> str | None:
    """Yahoo ticker of the portfolio holding named by ``text`` (CSV symbol or
    Yahoo ticker, case-insensitive), or None if it is not a holding."""
    wanted = text.strip().casefold()
    for (symbol, _exchange), ticker in load_provider_symbols(state).items():
        if wanted in (symbol.casefold(), ticker.casefold()):
            return ticker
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
        for sid, s in scenarios.items():
            shocks = ", ".join(f"{k} {v}%" for k, v in (s.get("price_changes_percent") or {}).items())
            lines.append(f"- {sid}: {s['description']}" + (f" (assumed instantaneous price changes: {shocks})" if shocks else ""))
    return "\n".join(lines)


def record_sources(state: Any, key: str, urls: list[str]) -> None:
    """Remember URLs a tool returned (assign a new list so ADK records the change)."""
    state[key] = sorted({*(state.get(key) or []), *urls})


def record_passages(state: Any, sources: list[dict[str, Any]]) -> None:
    """Remember the passages retrieved from each URL so figures later passed to a calculation
    can be checked against what a source really said (assign a new dict so ADK records it)."""
    stored = {url: list(texts) for url, texts in (state.get(RESEARCH_PASSAGES) or {}).items()}
    for source in sources:
        texts = stored.setdefault(source["url"], [])
        texts.extend(p["text"] for p in source["passages"] if p["text"] not in texts)
    state[RESEARCH_PASSAGES] = stored


def figure_in_passages(state: Mapping[str, Any], url: str, value: float) -> bool | None:
    """Does ``value`` (e.g. 15.7) appear as a number in the passages retrieved from ``url``?
    None when nothing was retrieved from that URL, so the check cannot be made."""
    key = _normalize_url(url)
    texts = [t for u, ts in (state.get(RESEARCH_PASSAGES) or {}).items() if _normalize_url(u) == key for t in ts]
    if not texts:
        return None
    number = f"{value:g}"
    tail = r"0*" if "." in number else r"(?:\.0+)?"
    pattern = re.compile(rf"(?<![\d.]){re.escape(number)}{tail}(?!\d)")
    return any(pattern.search(t) for t in texts)


def record_summary(state: Any, scope: str, companies: list[dict[str, Any]]) -> None:
    """Remember which companies an analysis covered (assign a new list so ADK records the change)."""
    state[SUMMARY_LOG] = [*(state.get(SUMMARY_LOG) or []), {"scope": scope, "companies": companies}]


def record_research(state: Any, entry: dict[str, Any]) -> None:
    """Keep what a research call found (assign a new list so ADK records the change)."""
    state[RESEARCH_LOG] = [*(state.get(RESEARCH_LOG) or []), entry]


def research_section(text: str, state: Mapping[str, Any], since: int) -> str:
    """Evidence check for the research done this turn, computed from the retrieved sources.

    Specialists and the manager only pass text along, so they can drop citations or
    soften labels. This section is built in code: the strongest label each cause can
    carry, the sources that actually support a candidate cause (with an excerpt), and an
    explicit statement when nothing relevant was found. Sources the text already links
    are not repeated, and sources that support nothing are never listed.
    """
    mentioned = {_normalize_url(u) for u in re.findall(r"https?://[^\s<>\"']+", text)}
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in (state.get(RESEARCH_LOG) or [])[since:]:
        key = (entry["symbol"], entry["topic"])
        if key not in best or len(entry["supporting"]) > len(best[key]["supporting"]):
            best[key] = entry
    lines = []
    for entry in best.values():
        head = f"- *{entry['company']}: {entry['topic']}* ({entry['period']})"
        if entry.get("budget_exhausted"):
            head += " [research budget reached: uninvestigated claims remain UNVERIFIED HYPOTHESIS, not disproven]"
        elif entry.get("timed_out"):
            head += " [partial: research time budget reached; uninvestigated claims remain UNVERIFIED HYPOTHESIS, not disproven]"
        if entry["supporting"] and entry.get("official_source_retrieved") is False:
            head += " [no official filing, report or release was inspected: news/analysis only, so no cause can be treated as established]"
        if not entry["supporting"]:
            lines.append(f"{head}: no relevant source was found, so the cause is an UNVERIFIED HYPOTHESIS.")
        else:
            groups: dict[str, list[str]] = {}
            for cause, label in entry["causes"].items():
                groups.setdefault(label, []).append(cause)
            parts = [f"at most {EVIDENCE_NAMES[label]}: {', '.join(groups[label])}" for label in ("confirmed", "plausible") if label in groups]
            if "unconfirmed" in groups:
                parts.append(f"no support in the inspected sources (UNVERIFIED HYPOTHESIS): {', '.join(groups['unconfirmed'])}")
            lines.append(f"{head}: " + "; ".join(parts) + ".")
            for src in entry["supporting"]:
                where = f" (p. {src['page']})" if src.get("page") else ""
                if _normalize_url(src["url"]) in mentioned:
                    lines.append(f"  - {src['citation']}")
                else:
                    lines.append(f"  - {src['citation']}: \"{src['excerpt']}\"{where}")
        for problem in entry.get("problems") or []:
            lines.append(f"  - NOT inspected / only partly inspected: {problem['url']} ({problem['reason']})")
    if not lines:
        return ""
    return (
        "**Evidence check** (computed from the retrieved sources; a label is the strongest the "
        "evidence allows, and a mention of a cause is not proof that it explains the change):\n"
        + "\n".join(lines)
    )


EVIDENCE_NAMES = {"confirmed": "CONFIRMED", "plausible": "INTERPRETATION", "unconfirmed": "UNVERIFIED HYPOTHESIS"}


def _normalize_url(url: str) -> str:
    return url.rstrip(".,;:!?)]}>").split("#")[0].rstrip("/").lower()


def unverified_links(text: str, state: Mapping[str, Any]) -> list[str]:
    """Links in ``text`` that no tool retrieved in this conversation."""
    known = {_normalize_url(u) for key in (NEWS_SOURCES, RESEARCH_SOURCES) for u in state.get(key) or []}
    found = re.findall(r"https?://[^\s<>\"']+", text)
    return sorted({url.rstrip(".,;:!?)]}>") for url in found if _normalize_url(url) not in known})
