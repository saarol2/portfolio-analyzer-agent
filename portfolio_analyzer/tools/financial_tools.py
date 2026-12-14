"""Tools owned by the Financial Analyst: statement-based analysis, peer comparison
and evidence research. All numbers come from Python; the model only interprets them."""

from datetime import date
from typing import Callable, Sequence

from google.adk.tools import ToolContext

from ..analytics.financials import (
    FinancialAnalysis,
    analyze_financials,
    comparison_table,
    period_alignment,
)
from ..data import map_bounded
from ..data.financial_statements import CompanyStatements
from ..data.fundamentals import CompanyFundamentals, FundamentalsError
from ..data.research import registered_domain
from ..data.service import MarketDataService
from . import state as st
from .research_tools import MAX_CAUSES, YAHOO_SYMBOL_PATTERN, name_matches, research_company

MAX_PEERS = 3
RELATIONSHIPS = ("direct", "industry_peer")

# Figures shown in a regular (concise) analysis; "detailed" returns everything.
SUMMARY_FIGURES = {
    "revenue_growth_fy", "revenue_growth_latest_quarter_yoy", "net_income_growth_fy",
    "net_income_growth_latest_quarter_yoy", "revenue_growth_ttm_yoy", "net_income_growth_ttm_yoy",
    "operating_margin_ttm", "operating_margin_fy", "net_margin_ttm", "net_margin_fy",
    "roe_ttm", "roe_fy", "roic_fy", "rotce_approx_ttm", "net_interest_income_growth_fy",
    "operating_cash_flow_ttm", "free_cash_flow_ttm", "free_cash_flow_fy",
    "capital_expenditure_ttm", "capital_expenditure_fy", "fcf_margin_ttm", "capex_to_revenue_ttm",
    "net_debt", "net_debt_to_ebitda_ttm", "trailing_pe", "forward_pe", "ev_to_ebitda_ttm",
    "fcf_yield_ttm", "trailing_pe_excluding_non_operating_approx", "price_to_book", "price_to_tangible_book",
}
DEFINITIONS = (
    "Yahoo Finance statement figures: TTM = last 4 consecutive quarters; balance-sheet = latest quarter; "
    "FCF = operating cash flow minus CapEx; net debt = total debt minus cash/short-term investments. "
    "Amounts keep ISO reporting currencies (never converted)."
)


def assess_peer(subject: CompanyFundamentals, peer: CompanyFundamentals) -> str:
    """How much Yahoo's own classification supports calling ``peer`` comparable."""
    if subject.industry and subject.industry == peer.industry:
        return "same_industry"
    if subject.sector and peer.sector:
        return "same_sector_only" if subject.sector == peer.sector else "different_sector"
    return "classification_unavailable"


def period_label(end: date) -> str:
    return f"Q{(end.month - 1) // 3 + 1} {end.year}"


def _serialize_figure(figure, *, include_value: bool) -> dict[str, object]:
    item: dict[str, object] = {"name": figure.name, "display": figure.display, "basis": figure.basis}
    if include_value:
        item["value"] = figure.value
    if figure.note:
        item["note"] = figure.note
    return item


def _serialize_analysis(analysis: FinancialAnalysis, detail: str) -> dict[str, object]:
    detailed = detail == "detailed"
    wanted = None if detailed else SUMMARY_FIGURES
    result: dict[str, object] = {
        "provider_symbol": analysis.provider_symbol,
        "company_name": analysis.company_name,
        "sector": analysis.sector,
        "industry": analysis.industry,
        "analysis_profile": analysis.profile,
        "reporting_currency": analysis.currency,
        "periods": {
            "latest_fiscal_year_end": str(analysis.fiscal_year_end),
            "trailing_twelve_months_end": str(analysis.ttm_end),
        },
        "figures": {
            group: [
                _serialize_figure(f, include_value=detailed)
                for f in figures
                if wanted is None or f.name in wanted
            ]
            for group, figures in analysis.groups.items()
        },
        "unavailable_figures": analysis.unavailable,
        "data_quality_flags": [
            {"severity": f.severity, "code": f.code, "message": f.message} for f in analysis.flags
        ],
        "notable_developments": [
            (
                {
                    "code": d.code,
                    "summary": d.summary,
                    "research_topic": d.research_topic,
                    "research_period": d.research_period or "latest reported quarter",
                    "candidate_causes_to_test": list(d.candidate_causes),
                }
                if detailed
                else {"code": d.code, "summary": d.summary}
            )
            for d in analysis.developments
        ],
    }
    if detailed or analysis.non_operating is not None:
        result["non_operating_income"] = analysis.non_operating
    result["period_comparability_notes"] = analysis.comparability_notes
    if detailed:
        result["history_table"] = analysis.history_table
        result["profit_bridge"] = analysis.profit_bridge
    return result


def make_financial_tools(data: MarketDataService) -> list[Callable]:
    def _fetch(
        tool_context: ToolContext, tickers: Sequence[str]
    ) -> tuple[dict[str, CompanyFundamentals], list[dict], list[dict]]:
        conversation_id = tool_context.state[st.CONVERSATION_ID]
        ordered = list(dict.fromkeys(tickers))

        def fetch_one(ticker: str):
            try:
                return ticker, data.get_fundamentals(conversation_id, ticker), None
            except FundamentalsError as error:
                return ticker, None, {"symbol": ticker, "message": str(error)}

        companies: dict[str, CompanyFundamentals] = {}
        retrieval: list[dict] = []
        failed: list[dict] = []
        for ticker, result, err in map_bounded(fetch_one, ordered):
            if err is not None:
                failed.append(err)
            elif result is not None:
                companies[ticker] = result.value
                retrieval.append({"symbol": ticker, **result.metadata()})
        return companies, retrieval, failed

    def _analyze_many(
        tool_context: ToolContext, companies: dict[str, CompanyFundamentals]
    ) -> list[tuple[str, FinancialAnalysis | None, dict | None, dict | None]]:
        conversation_id = tool_context.state[st.CONVERSATION_ID]

        def analyze_one(item: tuple[str, CompanyFundamentals]):
            ticker, company = item
            try:
                statements = data.get_statements(conversation_id, ticker)
            except FundamentalsError as error:
                return ticker, None, None, {"symbol": ticker, "message": str(error)}
            return ticker, analyze_financials(company, statements.value), {"symbol": ticker, **statements.metadata()}, None

        return map_bounded(analyze_one, list(companies.items()))

    def get_financial_analysis(symbols: list[str], detail: str, tool_context: ToolContext) -> dict:
        """Statement-based analysis of holdings: growth, profitability, cash flow,
        financial health and valuation, with data-quality checks.

        Every figure has a `basis` (the period it covers) and a `display` string
        to quote as is; amounts keep their own currency code and are never
        converted. Banks and insurers get a different metric set (no debt/EBITDA
        or free cash flow). `data_quality_flags` list inconsistencies in Yahoo's
        data (read them before trusting a figure); `unavailable_figures` lists
        what could not be calculated. `notable_developments` are unusual changes
        worth explaining: investigate them with research_financial_development.

        Args:
            symbols: Portfolio symbols or Yahoo tickers; an empty list means every holding.
            detail: "summary" for the key figures (regular analysis) or "detailed"
                for all figures plus multi-year history (in-depth analysis).
        """
        state = tool_context.state
        detail = "detailed" if detail.strip().lower() == "detailed" else "summary"
        tickers, failed = st.resolve_holding_tickers(state, symbols)
        companies, retrieval, fetch_failed = _fetch(tool_context, tickers)
        failed += fetch_failed

        results, analyses = [], []
        by_symbol = {entry["symbol"]: entry for entry in retrieval}
        for _ticker, analysis, meta, failure in _analyze_many(tool_context, companies):
            if failure:
                failed.append(failure)
                continue
            assert analysis is not None
            analyses.append(analysis)
            results.append(_serialize_analysis(analysis, detail))
            if meta is not None:
                by_symbol.setdefault(meta["symbol"], meta)

        return {
            "status": "ok" if results else "error",
            "detail": detail,
            "source": "Yahoo Finance via yfinance",
            "definitions": DEFINITIONS,
            "period_alignment": period_alignment(analyses) if len(analyses) > 1 else None,
            "companies": results,
            "data_retrieval": list(by_symbol.values()),
            "failed": failed,
        }

    def compare_companies(
        subject: str, peers: list[dict[str, str]], tool_context: ToolContext
    ) -> dict:
        """Check proposed competitors of a holding and compare them on many metrics.

        You propose peers from your business knowledge; this tool screens them.
        Peers do NOT have to be portfolio holdings (only the subject must be).
        A peer is rejected only when its ticker is invalid or returns no data
        (each rejection has a `reason_code` and the specific reason), its Yahoo
        company name does not match the name you gave (wrong ticker), or it has no
        rationale. A different Yahoo sector is only a caveat. Kept peers get
        `assessed_relationship`: "direct_competitor_candidate" only if you
        claimed "direct" AND Yahoo lists the same industry, otherwise
        "broader_industry_peer". Either way this is a model suggestion, not a
        verified fact. `comparison` is a table of growth, profitability, cash
        flow, leverage and valuation ratios (currency-free, each with its
        period); read `data_quality_flags` and the profiles' business summaries
        before explaining differences.

        Args:
            subject: Portfolio symbol (e.g. "NOVO-B") or its Yahoo ticker.
            peers: Up to three dicts with string values: "ticker" (Yahoo ticker),
                "name" (the company you mean), "relationship" ("direct" or
                "industry_peer") and "rationale" (one sentence on the specific
                business overlap).
        """
        state = tool_context.state
        subject_ticker = st.holding_ticker(state, subject)
        if subject_ticker is None:
            return {"status": "error", "message": f"{subject!r} is not a holding in this portfolio."}

        rejected: list[dict] = []
        proposed: dict[str, dict[str, str]] = {}
        for peer in peers:
            raw = peer.get("ticker", "")
            ticker = (st.holding_ticker(state, raw) or raw).strip().upper()
            relationship = peer.get("relationship", "").strip()
            reason = None
            if not YAHOO_SYMBOL_PATTERN.fullmatch(ticker):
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
            elif not peer.get("name", "").strip():
                reason = "the intended company name was not given"
            if reason:
                rejected.append({"ticker": ticker or raw, "reason_code": "invalid_request", "reason": reason})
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
                detail = next((f["message"] for f in failed if f["symbol"] == ticker), "")
                rejected.append({
                    "ticker": ticker,
                    "reason_code": "no_data_retrieved",
                    "reason": "Yahoo Finance returned no profile data for this ticker after a retry"
                    + (f" ({detail})" if detail else "")
                    + ". It may be a wrong exchange suffix (e.g. .ST Stockholm, .CO Copenhagen, .HE Helsinki, "
                    ".SW Zurich) or a temporary service failure; retry once with the corrected ticker. This is a "
                    "data-retrieval limitation, not a statement about whether the company is a competitor.",
                })
                continue
            if not name_matches(peer["name"], company.company_name):
                rejected.append({
                    "ticker": ticker,
                    "reason_code": "ticker_name_mismatch",
                    "reason": f"the ticker resolves to {company.company_name!r}, not {peer['name']!r}; "
                    "likely the wrong ticker",
                })
                continue
            evidence = assess_peer(subject_company, company)
            accepted[ticker] = company
            direct = peer["relationship"] == "direct" and evidence == "same_industry"
            assessments.append({
                "ticker": company.provider_symbol,
                "company_name": company.company_name,
                "claimed_relationship": peer["relationship"],
                "rationale": peer["rationale"].strip(),
                "yahoo_classification_evidence": evidence,
                "subject_industry": subject_company.industry,
                "peer_industry": company.industry,
                "assessed_relationship": "direct_competitor_candidate" if direct else "broader_industry_peer",
                "classification_caveat": (
                    f"Yahoo classifies it in a different sector ({company.sector}) than {subject_ticker} "
                    f"({subject_company.sector}); it is kept because the business overlap is the analyst's, "
                    "but treat the comparison cautiously."
                    if evidence == "different_sector" else None
                ),
            })

        analyses: list[FinancialAnalysis] = []
        quality: dict[str, list] = {}
        statements_failed: list[dict] = []
        for ticker, analysis, meta, failure in _analyze_many(
            tool_context, {subject_ticker: subject_company, **accepted}
        ):
            if failure:
                statements_failed.append({**failure, "effect": "excluded from the comparison table"})
                continue
            assert analysis is not None
            analyses.append(analysis)
            if meta is not None:
                retrieval.append(meta)
            quality[ticker] = [{"code": f.code, "message": f.message} for f in analysis.flags if f.severity == "warning"]

        def profile(company: CompanyFundamentals) -> dict[str, object]:
            return {
                "provider_symbol": company.provider_symbol,
                "company_name": company.company_name,
                "sector": company.sector,
                "industry": company.industry,
                "business_summary": company.business_summary,
                "financial_currency": company.financial_currency,
            }

        limitations: list[str] = []
        if len(analyses) < 2:
            limitations.append(
                "No competitor could be compared. Report the specific reasons in rejected_candidates and failed. "
                "Competitors do NOT need to be portfolio holdings, so never say a company cannot be analysed "
                "because it is not in the portfolio."
            )
        return {
            "status": "ok",
            "subject": subject_company.provider_symbol,
            "companies_compared": [a.provider_symbol for a in analyses],
            "limitations": limitations,
            "profiles": [profile(c) for c in (subject_company, *accepted.values())],
            "peer_assessments": assessments,
            "comparison": comparison_table(analyses) if len(analyses) > 1 else None,
            "data_quality_flags": quality,
            "rejected_candidates": rejected,
            "failed": statements_failed,
            "data_retrieval": retrieval,
            "source": "Yahoo Finance via yfinance",
        }

    async def research_financial_development(
        symbol: str, topic: str, candidate_causes: list[str], tool_context: ToolContext, period: str = ""
    ) -> dict:
        """Search for evidence explaining a financial development of a holding.

        Searches official filings and reports first, then earnings releases,
        IR pages and call transcripts, then financial news; fetches the pages
        and returns verbatim passages with citations. Use it for the
        `notable_developments` from get_financial_analysis or any unusual
        trend, never to guess. Every source returned was really retrieved, so
        cite only these `citation` strings.

        Args:
            symbol: Portfolio symbol (e.g. "GOOGL") or its Yahoo ticker.
            topic: What to explain, e.g. "capital expenditures and free cash flow".
            candidate_causes: Up to eight hypotheses to test, e.g.
                ["data centers", "AI infrastructure", "working capital"].
            period: Optional reporting period to look for, e.g. "Q3 2026" or
                "full year 2025". Defaults to the latest reported quarter.
        """
        state = tool_context.state
        ticker = st.holding_ticker(state, symbol)
        if ticker is None:
            return {"status": "error", "message": f"{symbol!r} is not a holding in this portfolio."}
        conversation_id = state[st.CONVERSATION_ID]
        company = data.get_fundamentals(conversation_id, ticker).value
        try:
            statements: CompanyStatements = data.get_statements(conversation_id, ticker).value
            ends = [d for rows in statements.quarterly.values() for d in rows]
            period = period.strip() or (period_label(max(ends)) if ends else "")
        except FundamentalsError:
            period = period.strip()
        causes = [c.strip() for c in candidate_causes if c.strip()][:MAX_CAUSES]
        return await research_company(
            data,
            state,
            ticker=ticker,
            name=company.company_name or ticker,
            domain=registered_domain(company.website),
            topic=topic,
            causes=causes,
            period=period,
        )

    return [get_financial_analysis, compare_companies, research_financial_development]
