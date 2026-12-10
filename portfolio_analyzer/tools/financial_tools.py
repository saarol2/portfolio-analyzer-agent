"""Tools owned by the Financial Analyst: fundamentals, statement-based analysis,
peer comparison and evidence research. All numbers come from Python; the model
only interprets them."""

import asyncio
import re
from datetime import date
from typing import Callable, Sequence

from google.adk.tools import ToolContext

from ..analytics.financials import (
    FinancialAnalysis,
    analyze_financials,
    comparison_table,
    period_alignment,
    format_amount,
)
from ..data.financial_statements import CompanyStatements
from ..data.fundamentals import CompanyFundamentals, FundamentalMetric, FundamentalsError
from ..data.research import gather_evidence, registered_domain, serialize_evidence, supporting_sources
from ..data.service import MarketDataService
from . import state as st

MAX_PEERS = 3
MAX_CAUSES = 8
RELATIONSHIPS = ("direct", "industry_peer")
_YAHOO_SYMBOL_PATTERN = re.compile(r"[A-Z0-9^=][A-Z0-9.^=-]{0,14}\Z")
_LEGAL_WORDS = {
    "inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "ab", "ag", "sa", "nv",
    "se", "oyj", "asa", "group", "holding", "holdings", "the", "and", "class", "ser",
}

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
    "Figures are calculated from Yahoo Finance statements. 'TTM' is the sum of the latest four "
    "reported quarters; balance-sheet items are as of the latest quarter; free cash flow is "
    "operating cash flow minus capital expenditure; net debt is total debt minus cash and "
    "short-term investments. Amounts use ISO currency codes (SEK, DKK, USD...) and are never converted."
)


def _display_metric(metric: FundamentalMetric) -> str | None:
    if metric.value is None:
        return None
    value = float(metric.value)
    if metric.unit == "ratio":
        return f"{value:.1f}x"
    if metric.unit == "fraction":
        return f"{value * 100:.2f}%"
    if metric.unit == "currency_per_share":
        return f"{metric.currency or '(currency not reported)'} {value:,.2f} per share"
    return format_amount(value, metric.currency)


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


def serialize_fundamentals(fundamentals: Sequence[CompanyFundamentals]) -> list[dict[str, object]]:
    """Profiles and Yahoo's headline metrics, each with basis and a display string.

    `retrieved_at` is when the data was downloaded. Metrics do not all share one
    period. Yahoo supplies no report publication date, so it is always null.
    """
    return [
        {
            "provider_symbol": c.provider_symbol,
            "company_name": c.company_name,
            "sector": c.sector,
            "industry": c.industry,
            "business_summary": c.business_summary,
            "website": c.website,
            "quote_currency": c.quote_currency,
            "financial_currency": c.financial_currency,
            "source": c.source,
            "retrieved_at": c.fetched_at.isoformat(),
            "report_publication_date": None,
            "report_publication_date_note": "Not provided by the data source.",
            "metrics": [
                {
                    "name": name,
                    "display": _display_metric(m),
                    "value": str(m.value) if m.value is not None else None,
                    "unit": m.unit,
                    "currency": m.currency,
                    "basis": describe_basis(m),
                    "period_end": m.period_end.isoformat() if m.period_end else None,
                }
                for name, m in c.metrics.items()
            ],
            "warnings": list(c.warnings),
        }
        for c in fundamentals
    ]


def name_matches(stated: str, actual: str | None) -> bool:
    """Does the company a ticker resolved to plausibly match the name the analyst intended?"""
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _LEGAL_WORDS}

    return bool(words(stated) & words(actual or ""))


def assess_peer(subject: CompanyFundamentals, peer: CompanyFundamentals) -> str:
    """How much Yahoo's own classification supports calling `peer` comparable."""
    if subject.industry and subject.industry == peer.industry:
        return "same_industry"
    if subject.sector and peer.sector:
        return "same_sector_only" if subject.sector == peer.sector else "different_sector"
    return "classification_unavailable"


def period_label(end: date) -> str:
    return f"Q{(end.month - 1) // 3 + 1} {end.year}"


def _serialize_analysis(analysis: FinancialAnalysis, detail: str) -> dict[str, object]:
    wanted = None if detail == "detailed" else SUMMARY_FIGURES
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
                {"name": f.name, "display": f.display, "value": f.value, "basis": f.basis, "note": f.note}
                for f in figures
                if wanted is None or f.name in wanted
            ]
            for group, figures in analysis.groups.items()
        },
        "non_operating_income": analysis.non_operating,
        "unavailable_figures": analysis.unavailable,
        "data_quality_flags": [
            {"severity": f.severity, "code": f.code, "message": f.message} for f in analysis.flags
        ],
        "notable_developments": [
            {
                "code": d.code,
                "summary": d.summary,
                "research_topic": d.research_topic,
                "research_period": d.research_period or "latest reported quarter",
                "candidate_causes_to_test": list(d.candidate_causes),
            }
            for d in analysis.developments
        ],
    }
    result["period_comparability_notes"] = analysis.comparability_notes
    if detail == "detailed":
        result["history"] = analysis.history
        result["history_table"] = analysis.history_table
        result["profit_bridge"] = analysis.profit_bridge
        result["cash_flow_context"] = analysis.cash_flow_context
    return result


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

    def _analyze(
        tool_context: ToolContext, company: CompanyFundamentals, ticker: str
    ) -> tuple[FinancialAnalysis | None, dict | None, dict | None]:
        """(analysis, retrieval metadata, failure). Never substitutes missing statements."""
        conversation_id = tool_context.state[st.CONVERSATION_ID]
        try:
            statements = data.get_statements(conversation_id, ticker)
        except FundamentalsError as error:
            return None, None, {"symbol": ticker, "message": str(error)}
        analysis = analyze_financials(company, statements.value)
        return analysis, {"symbol": ticker, **statements.metadata()}, None

    def get_company_fundamentals(symbols: list[str], tool_context: ToolContext) -> dict:
        """Retrieve company profiles and Yahoo's headline metrics for holdings.

        Gives sector, industry, business summary, website and headline metrics
        (market cap, revenue, EPS, P/E, cash, debt, dividend yield), each with a
        `basis` and a ready-to-quote `display`. Use get_financial_analysis for
        statement-based analysis; headline figures can disagree with statements.
        `retrieved_at` is the download time, not a reporting date, and the report
        publication date is not available.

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
        if not symbols:
            symbols = list(st.load_provider_symbols(state).values())
        tickers, failed = [], []
        for symbol in symbols:
            ticker = st.holding_ticker(state, symbol)
            if ticker is None:
                failed.append({"symbol": symbol, "message": "Not a holding in this portfolio."})
            else:
                tickers.append(ticker)
        companies, retrieval, fetch_failed = _fetch(tool_context, tickers)
        failed += fetch_failed
        results, analyses = [], []
        for ticker, company in companies.items():
            analysis, meta, failure = _analyze(tool_context, company, ticker)
            if failure:
                failed.append(failure)
                continue
            analyses.append(analysis)
            results.append(_serialize_analysis(analysis, detail))
            retrieval.append(meta)
        result = {
            "status": "ok" if results else "error",
            "detail": detail,
            "source": "Yahoo Finance via yfinance",
            "definitions": DEFINITIONS,
            "period_alignment": period_alignment(analyses) if len(analyses) > 1 else None,
            "companies": results,
            "data_retrieval": retrieval,
            "failed": failed,
        }
        if detail == "detailed":
            tool_context.state[st.DETAILED_FINANCIAL_RESULTS] = result
            st.record_summary(
                tool_context.state, "portfolio" if len(tickers) == len(st.load_provider_symbols(state)) else "selected",
                [_serialize_analysis(a, "summary") for a in analyses],
            )
        return result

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
        for ticker, company in {subject_ticker: subject_company, **accepted}.items():
            analysis, meta, failure = _analyze(tool_context, company, ticker)
            if failure:
                statements_failed.append({**failure, "effect": "excluded from the comparison table"})
                continue
            analyses.append(analysis)
            retrieval.append(meta)
            quality[ticker] = [{"code": f.code, "message": f.message} for f in analysis.flags if f.severity == "warning"]

        def profile(company: CompanyFundamentals) -> dict[str, object]:
            return {
                "provider_symbol": company.provider_symbol, "company_name": company.company_name,
                "sector": company.sector, "industry": company.industry,
                "business_summary": company.business_summary, "financial_currency": company.financial_currency,
            }

        compared = [a.provider_symbol for a in analyses]
        limitations: list[str] = []
        if len(analyses) < 2:
            limitations.append(
                "No competitor could be compared. Report the specific reasons in rejected_candidates and failed. "
                "Competitors do NOT need to be portfolio holdings, so never say a company cannot be analysed "
                "because it is not in the portfolio."
            )
        st.record_summary(
            state, "comparison",
            [_serialize_analysis(a, "summary") for a in analyses],
        )
        return {
            "status": "ok",
            "subject": subject_company.provider_symbol,
            "companies_compared": compared,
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

    def assess_bank_capital(
        symbol: str,
        cet1_ratio_percent: float,
        cet1_period: str,
        cet1_source_url: str,
        minimum_cet1_percent: float,
        requirement_period: str,
        requirement_source_url: str,
        tool_context: ToolContext,
        stress_capital_buffer_percent: float | None = None,
        gsib_surcharge_percent: float | None = None,
        countercyclical_buffer_percent: float | None = None,
        other_buffer_percent: float | None = None,
        approach: str = "",
    ) -> dict:
        """Compare a bank's reported CET1 ratio with its regulatory requirement (deterministic).

        Yahoo does not provide CET1, so first call research_financial_development
        (topic e.g. "CET1 ratio and regulatory capital requirements", causes
        ["CET1 ratio", "stress capital buffer", "G-SIB surcharge"], period the
        latest quarter) to retrieve the bank's earnings release, financial
        supplement or regulatory disclosure, then pass ONLY numbers that a
        retrieved passage states, with that source's URL. Python adds the
        requirement components and computes the buffer; do not do the arithmetic
        yourself. Leave a component as null when the sources do not state it
        (null means "not found", 0 means "stated as not applicable").

        Args:
            symbol: Portfolio symbol of the bank.
            cet1_ratio_percent: Reported CET1 ratio, e.g. 15.7.
            cet1_period: Period the ratio refers to, e.g. "Q3 2026 (30 Sep 2026)".
            cet1_source_url: URL of the retrieved source stating the ratio.
            minimum_cet1_percent: Regulatory minimum (e.g. 4.5 under Basel III).
            requirement_period: Period/date the requirement applies to.
            requirement_source_url: URL of the retrieved source for the requirement.
            stress_capital_buffer_percent: US stress capital buffer, if applicable.
            gsib_surcharge_percent: G-SIB surcharge, if applicable.
            countercyclical_buffer_percent: Countercyclical buffer, if applicable.
            other_buffer_percent: Any other stated CET1 buffer (e.g. conservation buffer, Pillar 2).
            approach: "Standardized" or "Advanced" if the source says which applies.
        """
        state = tool_context.state
        ticker = st.holding_ticker(state, symbol)
        if ticker is None:
            return {"status": "error", "message": f"{symbol!r} is not a holding in this portfolio."}
        retrieved = {u.rstrip("/").lower() for u in state.get(st.RESEARCH_SOURCES) or []}
        for name, value in (("cet1_ratio_percent", cet1_ratio_percent), ("minimum_cet1_percent", minimum_cet1_percent)):
            if not 0 < value < 50:
                return {"status": "error", "message": f"{name}={value} is not a plausible percentage."}
        components = {
            "minimum_cet1": minimum_cet1_percent,
            "stress_capital_buffer": stress_capital_buffer_percent,
            "gsib_surcharge": gsib_surcharge_percent,
            "countercyclical_buffer": countercyclical_buffer_percent,
            "other_buffer": other_buffer_percent,
        }
        for name, value in components.items():
            if value is not None and not 0 <= value < 30:
                return {"status": "error", "message": f"{name}={value} is not a plausible percentage."}
        provided = {k: v for k, v in components.items() if v is not None}
        missing = [k for k, v in components.items() if v is None and k != "other_buffer"]
        requirement = sum(provided.values())
        buffer = cet1_ratio_percent - requirement
        cet1_verified = cet1_source_url.rstrip("/").lower() in retrieved
        requirement_verified = requirement_source_url.rstrip("/").lower() in retrieved
        warnings = []
        if not cet1_verified:
            warnings.append("The CET1 source URL was not retrieved by research in this conversation: do not cite it or present the ratio as confirmed.")
        if not requirement_verified:
            warnings.append("The requirement source URL was not retrieved by research in this conversation: do not present the requirement as confirmed.")
        if missing:
            warnings.append(
                f"Components not found in the sources: {', '.join(missing)}. The requirement below EXCLUDES them, so the "
                "buffer is an upper bound; say which components are missing and that the true buffer may be smaller."
            )
        return {
            "status": "ok",
            "company": ticker,
            "approach": approach or "not stated",
            "reported_cet1_ratio": f"{cet1_ratio_percent:.2f}% ({cet1_period})",
            "requirement_period": requirement_period,
            "requirement_components_percent": {k: provided.get(k) for k in components},
            "total_requirement_percent": round(requirement, 2),
            "requirement_complete": not missing,
            "capital_buffer_percentage_points": round(buffer, 2),
            "buffer_over_minimum_only_percentage_points": round(cet1_ratio_percent - minimum_cet1_percent, 2),
            "meets_requirement": buffer >= 0,
            "sources": {
                "cet1": {"url": cet1_source_url, "retrieved_by_research": cet1_verified},
                "requirement": {"url": requirement_source_url, "retrieved_by_research": requirement_verified},
            },
            "warnings": warnings,
            "notes": [
                "Buffer = reported CET1 ratio minus the sum of the requirement components (all in percent of risk-weighted assets).",
                "The ratio and requirement may be measured at different dates and under different approaches (Standardized vs "
                "Advanced); state the periods and approach. Requirements can change (e.g. the stress capital buffer is reset "
                "annually); this is a historical comparison, not a forecast.",
            ],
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
        cite only these `citation` strings. `evidence_assessment.strength` is
        "supported" (official source with explanatory text), "limited" (only
        news/analysis) or "none". `cause_support` says whether each candidate
        cause is mentioned in the retrieved text; a mention is not proof, so
        read the passage and label the cause confirmed (a source says so),
        plausible (consistent with the evidence) or unverified (no evidence).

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
        name = company.company_name or ticker
        domain = registered_domain(company.website)
        identifier = f"{ticker}|{topic}|{'|'.join(causes)}|{period}"
        result = await asyncio.to_thread(
            data.get_research,
            conversation_id,
            identifier,
            lambda client: gather_evidence(
                client, company=name, domain=domain, topic=topic, causes=causes, period=period
            ),
        )
        evidence = serialize_evidence(result.value, causes)
        st.record_sources(state, st.RESEARCH_SOURCES, [s["url"] for s in evidence["sources"]])
        strength = evidence["evidence_assessment"]["strength"]
        supporting = supporting_sources(result.value, causes)
        st.record_research(state, {
            "company": name, "symbol": ticker, "topic": topic, "period": period or "period not determined",
            "causes": {c: v["max_supported_label"] for c, v in evidence["evidence_assessment"]["cause_support"].items()},
            "supporting": supporting,
        })
        return {
            "status": "ok" if strength != "none" else "no_evidence_found",
            "company": name,
            "topic": topic,
            "period_searched": period or "not determined",
            **evidence,
            "data_retrieval": result.metadata(),
            "guidance": (
                "No relevant source text was retrieved: state that the cause could not be verified."
                if strength == "none"
                else "Cite only the citations above. Do not claim a cause that no passage supports."
            ),
        }

    return [
        get_company_fundamentals, get_financial_analysis, compare_companies,
        research_financial_development, assess_bank_capital,
    ]
