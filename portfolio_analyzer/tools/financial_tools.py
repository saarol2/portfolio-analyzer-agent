"""Tools owned by the Financial Analyst: fundamentals, competitors, comparisons."""

import re
from typing import Callable, Sequence

from google.adk.tools import ToolContext

from ..analytics.competitors import (
    build_peer_comparison_candidates,
    serialize_peer_comparison_candidates,
)
from ..data.fundamentals import CompanyFundamentals, FundamentalMetric, FundamentalsError
from ..data.service import MarketDataService
from . import state as st

MAX_PEERS = 3
RELATIONSHIPS = ("direct", "industry_peer")
_YAHOO_SYMBOL_PATTERN = re.compile(r"[A-Z0-9^=][A-Z0-9.^=-]{0,14}\Z")


def describe_basis(metric: FundamentalMetric) -> str:
    """Plain-language statement of what period a metric represents."""
    end = metric.period_end.isoformat() if metric.period_end else None
    if metric.period == "trailing_12_months":
        return f"trailing 12 months ending {end}" if end else "trailing 12 months (end date not provided)"
    if metric.period == "most_recent_quarter":
        return f"balance as of quarter ending {end}" if end else "most recent quarter (end date not provided)"
    if metric.period == "forward":
        return "forward analyst estimate (no period end date provided)"
    return "current value at retrieval time"


def serialize_fundamentals(
    fundamentals: Sequence[CompanyFundamentals],
) -> list[dict[str, object]]:
    """Convert fundamentals to dictionaries that keep dates and basis explicit.

    `retrieved_at` is when the data was downloaded. Each metric's `basis` says
    which period it describes; metrics do not all share one period. Yahoo
    Finance supplies no report publication date, so it is always null.
    """
    return [
        {
            "provider_symbol": company.provider_symbol,
            "company_name": company.company_name,
            "sector": company.sector,
            "industry": company.industry,
            "business_summary": company.business_summary,
            "quote_currency": company.quote_currency,
            "financial_currency": company.financial_currency,
            "source": company.source,
            "retrieved_at": company.fetched_at.isoformat(),
            "report_publication_date": None,
            "report_publication_date_note": "Not provided by the data source.",
            "metrics": [
                {
                    "name": name,
                    "value": str(metric.value) if metric.value is not None else None,
                    "unit": metric.unit,
                    "currency": metric.currency,
                    "basis": describe_basis(metric),
                    "period_end": metric.period_end.isoformat() if metric.period_end else None,
                }
                for name, metric in company.metrics.items()
            ],
            "warnings": list(company.warnings),
        }
        for company in fundamentals
    ]


def assess_peer(subject: CompanyFundamentals, peer: CompanyFundamentals) -> str:
    """How much Yahoo's own classification supports calling `peer` comparable."""
    if subject.industry and subject.industry == peer.industry:
        return "same_industry"
    if subject.sector and peer.sector:
        return "same_sector_only" if subject.sector == peer.sector else "different_sector"
    return "classification_unavailable"


def make_financial_tools(data: MarketDataService) -> list[Callable]:
    def _fetch(
        tool_context: ToolContext, tickers: Sequence[str]
    ) -> tuple[dict[str, CompanyFundamentals], list[dict], list[dict]]:
        conversation_id = tool_context.state[st.CONVERSATION_ID]
        companies: dict[str, CompanyFundamentals] = {}
        retrieval: list[dict] = []
        failed: list[dict] = []
        for ticker in tickers:
            try:
                result = data.get_fundamentals(conversation_id, ticker)
            except FundamentalsError as error:
                failed.append({"symbol": ticker, "message": str(error)})
                continue
            companies[ticker] = result.value
            retrieval.append({"symbol": ticker, **result.metadata()})
        return companies, retrieval, failed

    def get_company_fundamentals(
        symbols: list[str], tool_context: ToolContext
    ) -> dict:
        """Retrieve profiles and financial metrics for portfolio holdings.

        Metrics (market cap, revenue, operating income, net income, EPS, P/E,
        cash, debt, free cash flow, dividend yield) come from Yahoo Finance.
        Each has a `basis` describing its period (TTM ending a date, quarter
        end, forward estimate or current); they do NOT all share one period.
        `retrieved_at` is the download time, not a reporting date; the report
        publication date is not available. Never calculate figures yourself.

        Args:
            symbols: Portfolio symbols (e.g. "NOVO-B") or their Yahoo tickers.
                Pass an empty list for every holding.
        """
        state = tool_context.state
        if not symbols:
            symbols = list(st.load_provider_symbols(state).values())
        tickers: list[str] = []
        failed: list[dict] = []
        for symbol in symbols:
            ticker = st.holding_ticker(state, symbol)
            if ticker is None:
                failed.append({"symbol": symbol, "message": "Not a holding in this portfolio."})
            else:
                tickers.append(ticker)
        companies, retrieval, fetch_failed = _fetch(tool_context, tickers)
        return {
            "status": "ok" if companies else "error",
            "companies": serialize_fundamentals(list(companies.values())),
            "data_retrieval": retrieval,
            "failed": failed + fetch_failed,
        }

    def compare_companies(
        subject: str, peers: list[dict[str, str]], tool_context: ToolContext
    ) -> dict:
        """Check proposed competitors of a portfolio holding and compare metrics.

        You propose peers from your business knowledge; this tool screens them.
        A peer is rejected when its ticker is invalid or unavailable, it has no
        rationale, or Yahoo classifies it in a different sector than the
        subject. Kept peers get `assessed_relationship`:
        "direct_competitor_candidate" only if you claimed "direct" AND Yahoo
        lists the same industry, otherwise "broader_industry_peer". Either way
        the relationship is a model suggestion, not a verified fact; judge
        business overlap from the returned business summaries and say so.
        Only metrics with matching unit, currency and period are comparable.

        Args:
            subject: Portfolio symbol (e.g. "NOVO-B") or its Yahoo ticker.
            peers: Up to three dicts with string values: "ticker" (Yahoo
                ticker), "relationship" ("direct" or "industry_peer") and
                "rationale" (one sentence on the specific business overlap).
        """
        state = tool_context.state
        subject_ticker = st.holding_ticker(state, subject)
        if subject_ticker is None:
            return {"status": "error", "message": f"{subject!r} is not a holding in this portfolio."}

        rejected: list[dict] = []
        proposed: dict[str, dict[str, str]] = {}
        for peer in peers:
            ticker = (st.holding_ticker(state, peer.get("ticker", "")) or peer.get("ticker", "")).strip().upper()
            relationship = peer.get("relationship", "").strip()
            reason = None
            if not _YAHOO_SYMBOL_PATTERN.fullmatch(ticker):
                reason = "not a valid Yahoo Finance ticker"
            elif ticker.casefold() == subject_ticker.casefold():
                reason = "it is the subject company itself"
            elif ticker in proposed:
                reason = "listed more than once"
            elif len(proposed) >= MAX_PEERS:
                reason = f"at most {MAX_PEERS} peers are compared"
            elif relationship not in RELATIONSHIPS:
                reason = f"relationship must be one of {RELATIONSHIPS}"
            elif not peer.get("rationale", "").strip():
                reason = "no rationale for the business overlap was given"
            if reason:
                rejected.append({"ticker": ticker or peer.get("ticker"), "reason": reason})
            else:
                proposed[ticker] = peer

        companies, retrieval, failed = _fetch(tool_context, [subject_ticker, *proposed])
        subject_company = companies.get(subject_ticker)
        if subject_company is None:
            return {"status": "error", "message": f"No fundamentals available for {subject_ticker}.", "failed": failed}

        assessments: list[dict] = []
        accepted: dict[str, CompanyFundamentals] = {}
        for ticker, peer in proposed.items():
            company = companies.get(ticker)
            if company is None:
                rejected.append({
                    "ticker": ticker,
                    "reason": "no Yahoo Finance data for this ticker (check the exchange "
                    "suffix, e.g. .ST Stockholm, .CO Copenhagen, .HE Helsinki, .SW Zurich); "
                    "it is NOT a verified competitor",
                })
                continue
            evidence = assess_peer(subject_company, company)
            if evidence == "different_sector":
                rejected.append({
                    "ticker": ticker,
                    "reason": f"Yahoo classifies it in a different sector ({company.sector}) "
                    f"than {subject_ticker} ({subject_company.sector})",
                })
                continue
            accepted[company.provider_symbol] = company
            direct = peer["relationship"] == "direct" and evidence == "same_industry"
            assessments.append({
                "ticker": company.provider_symbol,
                "claimed_relationship": peer["relationship"],
                "rationale": peer["rationale"].strip(),
                "yahoo_classification_evidence": evidence,
                "subject_industry": subject_company.industry,
                "peer_industry": company.industry,
                "assessed_relationship": (
                    "direct_competitor_candidate" if direct else "broader_industry_peer"
                ),
            })

        candidates = build_peer_comparison_candidates(
            holdings={subject_company.provider_symbol: subject_company},
            candidate_symbols_by_subject={subject_company.provider_symbol: list(accepted)},
            peer_fundamentals=accepted,
        )
        kept = [subject_company, *accepted.values()]
        return {
            "status": "ok",
            "subject": subject_company.provider_symbol,
            "companies": serialize_fundamentals(kept),
            "peer_assessments": assessments,
            "comparable_metrics": serialize_peer_comparison_candidates(candidates),
            "rejected_candidates": rejected,
            "data_retrieval": retrieval,
        }

    return [get_company_fundamentals, compare_companies]
