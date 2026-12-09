"""Tools owned by the Financial Analyst: fundamentals, competitors, comparisons."""

import re
from typing import Callable, Sequence

from google.adk.tools import ToolContext

from ..competitors import (
    build_peer_comparison_candidates,
    serialize_peer_comparison_candidates,
)
from ..data_service import MarketDataService
from ..fundamentals import CompanyFundamentals, FundamentalsError
from . import state as st

MAX_PEERS = 3
_YAHOO_SYMBOL_PATTERN = re.compile(r"[A-Z0-9^=][A-Z0-9.^=-]{0,14}\Z")


def serialize_fundamentals(
    fundamentals: Sequence[CompanyFundamentals],
) -> list[dict[str, object]]:
    """Convert normalized fundamentals into JSON-compatible dictionaries."""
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
            "metrics": [
                {
                    "name": name,
                    "value": str(metric.value) if metric.value is not None else None,
                    "unit": metric.unit,
                    "currency": metric.currency,
                    "period": metric.period,
                    "period_end": (
                        metric.period_end.isoformat() if metric.period_end else None
                    ),
                }
                for name, metric in company.metrics.items()
            ],
            "warnings": list(company.warnings),
        }
        for company in fundamentals
    ]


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
            retrieval.append(
                {"symbol": result.value.provider_symbol, **result.metadata()}
            )
        return companies, retrieval, failed

    def get_company_fundamentals(
        symbols: list[str], tool_context: ToolContext
    ) -> dict:
        """Retrieve company profiles and financial metrics from Yahoo Finance.

        Metrics include market cap, revenue, operating income, net income, EPS,
        P/E ratios, cash, debt, free cash flow and dividend yield, each with
        unit, currency and period. Values are calculated by the data provider;
        never compute or estimate figures yourself.

        Args:
            symbols: Portfolio symbols (e.g. "NOVO-B") or Yahoo tickers
                (e.g. "LLY"). Pass an empty list for every portfolio holding.
        """
        state = tool_context.state
        if not symbols:
            symbols = list(st.load_provider_symbols(state).values())
        tickers = [st.resolve_symbol(state, s) for s in symbols]
        companies, retrieval, failed = _fetch(tool_context, tickers)
        return {
            "status": "ok" if companies else "error",
            "companies": serialize_fundamentals(list(companies.values())),
            "data_retrieval": retrieval,
            "failed": failed,
        }

    def compare_companies(
        subject: str, peers: list[str], tool_context: ToolContext
    ) -> dict:
        """Validate competitor candidates and compare their financial metrics.

        Use this for "who are the competitors" and "how does X compare with Y"
        questions. Propose up to three peer tickers from your business
        knowledge, then judge from the returned profiles (sector, industry,
        business summary) whether each is a genuine competitor. Only metrics
        with matching unit, currency and period appear in
        comparable_metrics; relative_position is calculated for you.

        Args:
            subject: Portfolio symbol (e.g. "NOVO-B") or Yahoo ticker.
            peers: Yahoo tickers of candidate competitors (e.g. ["LLY"]).
        """
        state = tool_context.state
        subject_ticker = st.resolve_symbol(state, subject)
        skipped: list[str] = []
        peer_tickers: list[str] = []
        for peer in peers:
            ticker = st.resolve_symbol(state, peer).upper()
            if not _YAHOO_SYMBOL_PATTERN.fullmatch(ticker):
                skipped.append(f"{peer!r} is not a valid Yahoo Finance ticker.")
            elif ticker.casefold() == subject_ticker.casefold():
                skipped.append(f"{ticker} is the subject company itself.")
            elif ticker in peer_tickers:
                skipped.append(f"{ticker} was listed more than once.")
            elif len(peer_tickers) >= MAX_PEERS:
                skipped.append(f"{ticker} skipped; at most {MAX_PEERS} peers.")
            else:
                peer_tickers.append(ticker)

        companies, retrieval, failed = _fetch(
            tool_context, [subject_ticker, *peer_tickers]
        )
        subject_company = companies.get(subject_ticker)
        if subject_company is None:
            return {
                "status": "error",
                "message": f"No fundamentals available for {subject_ticker}.",
                "failed": failed,
            }
        peer_companies = {
            c.provider_symbol: c for t, c in companies.items() if t != subject_ticker
        }
        candidates = build_peer_comparison_candidates(
            holdings={subject_company.provider_symbol: subject_company},
            candidate_symbols_by_subject={
                subject_company.provider_symbol: list(peer_companies)
            },
            peer_fundamentals=peer_companies,
        )
        return {
            "status": "ok",
            "subject": subject_company.provider_symbol,
            "companies": serialize_fundamentals(list(companies.values())),
            "comparable_metrics": serialize_peer_comparison_candidates(candidates),
            "skipped_candidates": skipped,
            "failed": failed,
            "data_retrieval": retrieval,
        }

    return [get_company_fundamentals, compare_companies]
