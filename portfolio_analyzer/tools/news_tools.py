"""Tools owned by the News Analyst."""

from concurrent.futures import ThreadPoolExecutor
import re
from datetime import datetime
from typing import Callable

from google.adk.tools import ToolContext

from ..data.fundamentals import FundamentalsError
from ..data.news import CompanyNews, NewsArticle, NewsDataError
from ..data.service import MarketDataService
from . import state as st
from ..data.research import registered_domain
from .financial_tools import name_matches, research_company

_SYMBOL = re.compile(r"[A-Z0-9^=][A-Z0-9.^=-]{0,14}\Z")
_OPINION = (
    "price target", "analyst", "upgrade", "downgrade", "rating", "overweight", "outperform", "should you buy",
    "is it a buy", "a buy", "stocks to buy", "top stocks", "best stocks", "better buy", "buy now", "to watch",
)
_SPECULATIVE = (
    "reportedly", "rumor", "rumour", "could", "might", "may ", "in talks", "considering", "sources say",
    "according to people", "speculat", "expected to", "plans to", "poised to", "would",
)
_MATERIAL = (
    ("earnings or guidance", ("earnings", "revenue", "guidance", "outlook", "profit", "quarter", "forecast", "results")),
    ("M&A or capital allocation", ("acqui", "merger", "buyback", "dividend", "divest", "stake", "spin-off", "offering")),
    ("regulatory or legal", ("lawsuit", "antitrust", "regulat", "fine", "probe", "investigation", "sanction", "ban", "tariff", "export", "approval", "fda", "recall")),
    ("business or competitive", ("contract", "deal", "launch", "partnership", "supply", "capacity", "restructur", "layoff", "ceo", "trial", "data center", "chip")),
)

# What could really move the business: channel -> (keywords, weight). A strong, specific signal
# scores 40+; a generic business word alone scores little, so ordinary announcements stay low.
_CHANNELS = {
    "revenue": (("guidance", "outlook", "sales", "orders", "demand", "volumes", "organic growth", "customer", "contract", "market share", "results", "earnings"), 40),
    "margins": (("margin", "profit warning", "cost increase", "price increase", "tariff", "impairment", "write-down", "restructur", "layoff", "job cuts", "inflation"), 40),
    "competition": (("competitor", "rival", "market share", "launch", "trial", "patent", "disrupt"), 25),
    "regulation": (("antitrust", "lawsuit", "regulat", "fine", "probe", "investigation", "sanction", "ban", "tariff", "approval", "fda", "recall", "settlement", "ruling"), 40),
    "capital allocation": (("acqui", "merger", "buyback", "dividend", "divest", "spin-off", "offering", "share repurchase", "capital raise"), 40),
    "financial risk": (("bankrupt", "default", "liquidity", "going concern", "credit rating", "debt", "write-down", "impairment", "profit warning", "cyberattack", "data breach", "downgrades its"), 45),
}
_WEAK = ("contract", "deal", "launch", "partnership", "supply", "capacity", "ceo", "data center", "chip", "customer", "trial", "demand", "sales", "orders", "debt")
_ORDINARY = (
    "appoints", "appointed", "names new", "to present at", "to participate", "to host", "conference", "webinar", "award",
    "recognized", "recognised", "ranked", "sustainability report", "esg", "anniversary", "joins", "opens office", "celebrates",
    "pilot", "collaboration", "memorandum of understanding", "mou", "to announce", "announces date", "sponsor", "ambassador",
)
_LEADERSHIP = ("ceo", "cfo", "chief executive", "chief financial", "chairman", "chair ")
_POSITIVE = ("raises", "raised", "beats", "beat expectations", "record", "surge", "wins", "approval", "approved", "growth", "increases dividend", "expands", "strong", "boost", "upgrad")
_NEGATIVE = ("cuts", "cut ", "misses", "missed", "warns", "warning", "falls", "plunge", "lawsuit", "fined", "fine ", "probe", "investigation", "recall", "impairment", "write-down", "layoff", "job cuts", "delay", "ban", "weak", "decline", "loss", "default", "slump", "breach")
_QUANTIFIED = re.compile(r"[$€£]\s?\d|\d[\d.,]*\s?(?:billion|million|bn|mln|%)|\b\d+\s?(?:percent|per cent)\b", re.IGNORECASE)


def _has(text: str, word: str) -> bool:
    """Whole-word match for short words ("ban" must not match "bank"), prefix match for stems."""
    word = word.strip()
    return bool(re.search(r"\b" + re.escape(word) + (r"\b" if len(word) <= 4 else ""), text))


def classify_article(title: str | None, summary: str | None) -> dict[str, object]:
    """Keyword-based hint about what kind of item an article is and how likely it is to matter.

    ``materiality_score`` (0-100) rewards a credible potential effect on revenue, margins,
    competition, regulation, capital allocation or financial risk, and more so when the item is
    quantified; it is reduced for speculation and for ordinary corporate announcements (new hires,
    awards, conferences, small partnerships). ``implication_hint`` is positive, negative or
    uncertain. It is a heuristic to help prioritise, not a judgement: the analyst must still read
    the article text and explain why a development matters."""
    text = f"{title or ''} {summary or ''}".lower()
    channels = [name for name, (words, _) in _CHANNELS.items() if any(_has(text, w) for w in words)]
    ordinary = any(_has(text, w) for w in _ORDINARY) and not any(_has(text, w) for w in _LEADERSHIP)
    speculative = any(_has(text, w) for w in _SPECULATIVE)
    positive, negative = any(_has(text, w) for w in _POSITIVE), any(_has(text, w) for w in _NEGATIVE)
    if any(_has(text, word) for word in _OPINION):
        evidence, topic, hint, score = "analyst_opinion", "analyst commentary, rating or stock-picking", "low", 0
        channels, ordinary = [], False
    else:
        topic = next((name for name, words in _MATERIAL if any(_has(text, w) for w in words)), "general")
        weights = []
        for name in channels:
            words, weight = _CHANNELS[name]
            hits = [w for w in words if _has(text, w)]
            weights.append(15 if all(w in _WEAK for w in hits) else weight)
        score = (max(weights) + 10 * (len(weights) - 1)) if weights else 0
        if score and _QUANTIFIED.search(f"{title or ''} {summary or ''}"):
            score += 15
        if speculative:
            score -= 15
        if ordinary:
            score -= 25
        score = max(0, min(100, score))
        evidence = "speculative" if speculative else ("reported" if topic != "general" else "unclear")
        hint = "check" if speculative else "likely_material" if score >= 40 else "check" if score >= 20 else "low"
        if speculative and score < 20:
            hint = "low"
    if evidence == "speculative" or (positive and negative) or not (positive or negative) or evidence == "analyst_opinion":
        implication = "uncertain"
    else:
        implication = "positive" if positive else "negative"
    return {
        "evidence_type_hint": evidence,
        "topic_hint": topic,
        "materiality_hint": hint,
        "materiality_score": score,
        "impact_channels": channels,
        "implication_hint": implication,
        "ordinary_announcement": ordinary,
        "note": "Keyword heuristic only; verify from text, not a forecast.",
    }


def _article(article: NewsArticle) -> dict[str, object]:
    """Article metadata exactly as provided, plus a ready-made citation.

    Fields the provider did not supply stay null and are listed in
    `missing_metadata`; the citation says so instead of guessing.
    """
    missing = [
        name
        for name, value in (
            ("title", article.title),
            ("publisher", article.publisher),
            ("published_at", article.published_at),
            ("url", article.url),
        )
        if not value
    ]
    title = article.title or "(title not provided)"
    headline = f"[{title}]({article.url})" if article.url else f"{title} (no link provided)"
    published = (
        article.published_at.date().isoformat()
        if article.published_at
        else "publication date not provided"
    )
    summary = article.summary
    if summary and len(summary) > 300:
        summary = summary[:297].rstrip() + "..."
    return {
        "article_id": article.article_id,
        "title": article.title or None,
        "summary": summary,
        "publisher": article.publisher,
        "published_at": article.published_at.isoformat() if article.published_at else None,
        "url": article.url,
        "related_symbols": list(article.related_symbols),
        "missing_metadata": missing,
        "assessment": classify_article(article.title, article.summary),
        "citation": f"{headline} — {article.publisher or 'publisher not provided'}, {published}",
    }


def serialize_news(company: CompanyNews) -> dict[str, object]:
    """Articles ordered by potential materiality (then recency), not by the provider's order."""
    articles = sorted(
        (_article(a) for a in company.articles),
        key=lambda a: (-a["assessment"]["materiality_score"], -(a["published_at"] and datetime.fromisoformat(a["published_at"]).timestamp() or 0)),
    )
    for rank, article in enumerate(articles, 1):
        article["materiality_rank"] = rank
    material = [a["article_id"] for a in articles if a["assessment"]["materiality_hint"] == "likely_material"]
    return {
        "provider_symbol": company.provider_symbol,
        "source": company.source,
        "freshness_window_days": company.freshness_window_days,
        "articles": articles,
        "likely_material_article_ids": material,
        "ranking_note": (
            "Ordered by keyword materiality score (heuristic): " + (
                "no material news was found; say so rather than padding."
                if not material else "verify top items yourself and keep only material ones.")
        ),
        "warnings": list(company.warnings),
    }


def make_news_tools(data: MarketDataService) -> list[Callable]:
    def get_company_news(symbols: list[str], tool_context: ToolContext) -> dict:
        """Retrieve recent Yahoo Finance news for portfolio holdings.

        Returns up to five recent articles per company. Each article has its
        title, publisher, publication time (`published_at`), URL and a
        ready-made `citation`; any metadata the provider did not supply is
        null and named in `missing_metadata`. `data_retrieval.retrieved_at` is
        when the data was downloaded, which is NOT the publication date.
        Failures are reported per company in `failed`.

        Args:
            symbols: Portfolio symbols (e.g. "NOVO-B") or their Yahoo tickers.
                Pass an empty list for news on every holding.
        """
        state = tool_context.state
        if not symbols:
            symbols = list(st.load_provider_symbols(state).values())
        conversation_id = state[st.CONVERSATION_ID]
        tickers: list[str] = []
        failed: list[dict] = []
        for symbol in symbols:
            ticker = st.holding_ticker(state, symbol)
            if ticker is None:
                failed.append({"symbol": symbol, "message": "Not a holding in this portfolio."})
            else:
                tickers.append(ticker)

        def fetch_one(ticker: str):
            try:
                result = data.get_news(conversation_id, ticker)
            except NewsDataError as error:
                return ticker, None, {"symbol": ticker, "message": str(error)}
            return ticker, result, None

        if len(tickers) <= 1:
            outcomes = [fetch_one(t) for t in tickers]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(tickers))) as pool:
                outcomes = list(pool.map(fetch_one, tickers))

        companies: list[dict] = []
        retrieval: list[dict] = []
        for ticker, result, err in outcomes:
            if err is not None:
                failed.append(err)
            elif result is not None:
                companies.append(serialize_news(result.value))
                retrieval.append({"symbol": ticker, **result.metadata()})
        st.record_sources(
            state, st.NEWS_SOURCES, [a["url"] for c in companies for a in c["articles"] if a["url"]]
        )
        return {
            "status": "ok" if companies else "error",
            "companies": companies,
            "data_retrieval": retrieval,
            "failed": failed,
        }

    def search_company_news(company_name: str, ticker: str, tool_context: ToolContext) -> dict:
        """Retrieve recent Yahoo Finance news about ANY listed company.

        Use ONLY when the user explicitly asks about a company that is not a
        portfolio holding (e.g. "What are the most important recent developments
        concerning Nvidia?"). For portfolio holdings use get_company_news. This
        is a news search only; it does not provide financial analysis.

        The ticker is checked against Yahoo's company profile; a ticker that
        resolves to a different company is refused so news is never taken from
        the wrong company. Results have the same fields as get_company_news.

        Args:
            company_name: The company the user asked about, e.g. "Nvidia".
            ticker: Its primary-listing Yahoo ticker, e.g. "NVDA" (suffixes such
                as .ST, .CO, .HE, .SW, .DE, .PA, .L for non-US listings).
        """
        state = tool_context.state
        conversation_id = state[st.CONVERSATION_ID]
        symbol = (st.holding_ticker(state, ticker) or ticker).strip().upper()
        if not _SYMBOL.fullmatch(symbol):
            return {"status": "error", "message": f"{ticker!r} is not a valid Yahoo Finance ticker."}
        identity_note = None
        resolved_name = None
        try:
            resolved_name = data.get_fundamentals(conversation_id, symbol).value.company_name
        except FundamentalsError as error:
            identity_note = (
                f"The company behind {symbol} could not be verified ({error}); say the identity is unverified."
            )
        if resolved_name is not None and not name_matches(company_name, resolved_name):
            return {
                "status": "error",
                "message": f"{symbol} resolves to {resolved_name!r}, not {company_name!r}; probably the wrong ticker. "
                "Retry once with the corrected ticker.",
            }
        try:
            result = data.get_news(conversation_id, symbol)
        except NewsDataError as error:
            return {"status": "error", "message": f"No news could be retrieved for {symbol}: {error}"}
        company = serialize_news(result.value)
        st.record_sources(state, st.NEWS_SOURCES, [a["url"] for a in company["articles"] if a["url"]])
        return {
            "status": "ok",
            "scope": "general news search outside the portfolio",
            "portfolio_holding": st.holding_ticker(state, symbol) is not None,
            "requested_company": company_name,
            "resolved_company": resolved_name,
            "identity_note": identity_note,
            "company": company,
            "data_retrieval": {"symbol": symbol, **result.metadata()},
        }

    async def research_company_development(
        company_name: str, ticker: str, topic: str, tool_context: ToolContext,
        candidate_causes: list[str] | None = None, period: str = "",
    ) -> dict:
        """Find OFFICIAL sources for a news item or development at ANY listed company.

        News headlines (get_company_news / search_company_news) are secondary
        sources. Use this to check an important development, or to explain why
        something happened, against the company's own annual/interim reports,
        SEC or other regulatory filings, earnings releases and call transcripts
        (and regulators), before presenting it as fact. It works for portfolio
        holdings and for companies outside the portfolio. Every source returned
        was really retrieved; cite only the returned `citation` strings, each
        beside the claim its passage supports. `evidence_assessment` says whether
        an official source was retrieved; if not, say so and treat the news item
        as reported by the press only.

        Args:
            company_name: The company, e.g. "Nvidia".
            ticker: Its primary-listing Yahoo ticker, e.g. "NVDA".
            topic: The development to verify, e.g. "export restrictions on China sales".
            candidate_causes: Optional hypotheses/claims to test against the text.
            period: Optional period, e.g. "Q3 2026" or "full year 2025".
        """
        state = tool_context.state
        conversation_id = state[st.CONVERSATION_ID]
        symbol = (st.holding_ticker(state, ticker) or ticker).strip().upper()
        if not _SYMBOL.fullmatch(symbol):
            return {"status": "error", "message": f"{ticker!r} is not a valid Yahoo Finance ticker."}
        try:
            profile = data.get_fundamentals(conversation_id, symbol).value
        except FundamentalsError as error:
            return {"status": "error", "message": f"The company behind {symbol} could not be verified ({error}); official sources were not searched."}
        if profile.company_name is not None and not name_matches(company_name, profile.company_name):
            return {
                "status": "error",
                "message": f"{symbol} resolves to {profile.company_name!r}, not {company_name!r}; probably the wrong ticker. "
                "Retry once with the corrected ticker.",
            }
        causes = [c.strip() for c in (candidate_causes or []) if c.strip()][:8]
        result = await research_company(
            data, state, ticker=symbol, name=profile.company_name or company_name, domain=registered_domain(profile.website),
            topic=topic, causes=causes, period=period.strip(),
        )
        return {**result, "portfolio_holding": st.holding_ticker(state, symbol) is not None}

    return [get_company_news, search_company_news, research_company_development]
