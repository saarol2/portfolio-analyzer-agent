"""Tools owned by the News Analyst."""

from datetime import datetime
import re
from typing import Callable

from google.adk.tools import ToolContext

from ..data import map_bounded
from ..data.news import CompanyNews, NewsArticle, NewsDataError
from ..data.research import registered_domain
from ..data.service import MarketDataService
from . import state as st
from .research_tools import MAX_CAUSES, research_company, verify_company_ticker

_OPINION = (
    "price target", "analyst", "upgrade", "downgrade", "rating", "overweight", "outperform",
    "should you buy", "is it a buy", "a buy", "stocks to buy", "top stocks", "best stocks",
    "better buy", "buy now", "to watch",
)
_SPECULATIVE = (
    "reportedly", "rumor", "rumour", "could", "might", "may ", "in talks", "considering",
    "sources say", "according to people", "speculat", "expected to", "plans to", "poised to", "would",
)
_ROUTINE = (
    "appoints", "appointed", "names new", "to present at", "to participate", "to host", "conference",
    "webinar", "award", "recognized", "recognised", "ranked", "sustainability report", "esg",
    "anniversary", "joins", "opens office", "celebrates", "pilot", "collaboration",
    "memorandum of understanding", "mou", "to announce", "announces date", "sponsor", "ambassador",
)
_LEADERSHIP = ("ceo", "cfo", "chief executive", "chief financial", "chairman", "chair ")
_CATEGORY_PRIORITY = {
    "news": 0,
    "speculative": 1,
    "routine_announcement": 2,
    "analyst_opinion": 3,
}


def _has(text: str, word: str) -> bool:
    """Whole-word match for short words ('ban' != 'bank'), prefix match for longer stems."""
    word = word.strip()
    return bool(re.search(r"\b" + re.escape(word) + (r"\b" if len(word) <= 4 else ""), text))


def classify_article(title: str | None, summary: str | None) -> dict[str, object]:
    """Lightweight keyword filter tagging analyst opinion, routine PR, and speculation.

    Intended only to deprioritise obvious noise before the News Analyst reads the
    article titles and summaries; materiality and implications are judged by the analyst.
    """
    text = f"{title or ''} {summary or ''}".lower()
    if any(_has(text, w) for w in _OPINION):
        category = "analyst_opinion"
    elif any(_has(text, w) for w in _ROUTINE) and not any(_has(text, w) for w in _LEADERSHIP):
        category = "routine_announcement"
    elif any(_has(text, w) for w in _SPECULATIVE):
        category = "speculative"
    else:
        category = "news"
    return {
        "category": category,
        "low_priority": category in ("analyst_opinion", "routine_announcement"),
    }


def _article(article: NewsArticle) -> dict[str, object]:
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
    published = article.published_at.date().isoformat() if article.published_at else "publication date not provided"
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
    """Order articles with reported news first, speculative next, and low-priority noise last (recency within each tier)."""
    articles = sorted(
        (_article(a) for a in company.articles),
        key=lambda a: (
            _CATEGORY_PRIORITY[a["assessment"]["category"]],
            -(datetime.fromisoformat(a["published_at"]).timestamp() if a["published_at"] else 0),
        ),
    )
    has_non_noise = any(not a["assessment"]["low_priority"] for a in articles)
    result: dict[str, object] = {
        "provider_symbol": company.provider_symbol,
        "source": company.source,
        "freshness_window_days": company.freshness_window_days,
        "articles": articles,
        "warnings": list(company.warnings),
    }
    if articles and not has_non_noise:
        result["note"] = "All retrieved items appear to be analyst commentary or routine announcements; say so rather than padding if none are material."
    return result


def make_news_tools(data: MarketDataService) -> list[Callable]:
    def get_company_news(symbols: list[str], tool_context: ToolContext) -> dict:
        """Retrieve recent Yahoo Finance news for portfolio holdings.

        Args:
            symbols: Portfolio symbols (e.g. "NOVO-B") or their Yahoo tickers.
                Pass an empty list for news on every holding.
        """
        state = tool_context.state
        conversation_id = state[st.CONVERSATION_ID]
        tickers, failed = st.resolve_holding_tickers(state, symbols)

        def fetch_one(ticker: str):
            try:
                return ticker, data.get_news(conversation_id, ticker), None
            except NewsDataError as error:
                return ticker, None, {"symbol": ticker, "message": str(error)}

        companies: list[dict] = []
        retrieval: list[dict] = []
        for ticker, result, err in map_bounded(fetch_one, tickers):
            if err is not None:
                failed.append(err)
            elif result is not None:
                companies.append(serialize_news(result.value))
                retrieval.append({"symbol": ticker, **result.metadata()})
        st.record_sources(state, st.NEWS_SOURCES, [a["url"] for c in companies for a in c["articles"] if a["url"]])
        for company in companies:
            st.record_news(state, {
                "symbol": company["provider_symbol"],
                "articles": [
                    {
                        "url": a["url"],
                        "citation": a["citation"],
                        "low_priority": bool(a["assessment"]["low_priority"]),
                    }
                    for a in company["articles"]
                    if a["url"]
                ],
            })
        return {
            "status": "ok" if companies else "error",
            "companies": companies,
            "data_retrieval": retrieval,
            "failed": failed,
        }

    def search_company_news(company_name: str, ticker: str, tool_context: ToolContext) -> dict:
        """Retrieve recent Yahoo Finance news about ANY listed company outside the portfolio.

        Args:
            company_name: The company the user asked about, e.g. "Nvidia".
            ticker: Its primary-listing Yahoo ticker, e.g. "NVDA".
        """
        state = tool_context.state
        symbol, profile, error_msg, identity_note = verify_company_ticker(
            data, state, ticker=ticker, company_name=company_name, require_profile=False
        )
        if error_msg or symbol is None:
            return {"status": "error", "message": error_msg or "Invalid ticker."}
        try:
            result = data.get_news(state[st.CONVERSATION_ID], symbol)
        except NewsDataError as error:
            return {"status": "error", "message": f"No news could be retrieved for {symbol}: {error}"}
        company = serialize_news(result.value)
        st.record_sources(state, st.NEWS_SOURCES, [a["url"] for a in company["articles"] if a["url"]])
        st.record_news(state, {
            "symbol": company["provider_symbol"],
            "articles": [
                {
                    "url": a["url"],
                    "citation": a["citation"],
                    "low_priority": bool(a["assessment"]["low_priority"]),
                }
                for a in company["articles"]
                if a["url"]
            ],
        })
        return {
            "status": "ok",
            "scope": "general news search outside the portfolio",
            "portfolio_holding": st.holding_ticker(state, symbol) is not None,
            "requested_company": company_name,
            "resolved_company": profile.company_name if profile else None,
            "identity_note": identity_note,
            "company": company,
            "data_retrieval": {"symbol": symbol, **result.metadata()},
        }

    async def research_company_development(
        company_name: str,
        ticker: str,
        topic: str,
        tool_context: ToolContext,
        candidate_causes: list[str] | None = None,
        period: str = "",
    ) -> dict:
        """Find OFFICIAL sources for a news item or development at ANY listed company.

        Args:
            company_name: The company, e.g. "Nvidia".
            ticker: Its primary-listing Yahoo ticker, e.g. "NVDA".
            topic: The development to verify, e.g. "export restrictions on China sales".
            candidate_causes: Optional hypotheses/claims to test against the text.
            period: Optional period, e.g. "Q3 2026" or "full year 2025".
        """
        state = tool_context.state
        symbol, profile, error_msg, _ = verify_company_ticker(
            data, state, ticker=ticker, company_name=company_name, require_profile=True
        )
        if error_msg or symbol is None or profile is None:
            return {"status": "error", "message": error_msg or "Company could not be verified."}
        causes = [c.strip() for c in (candidate_causes or []) if c.strip()][:MAX_CAUSES]
        result = await research_company(
            data,
            state,
            ticker=symbol,
            name=profile.company_name or company_name,
            domain=registered_domain(profile.website),
            topic=topic,
            causes=causes,
            period=period.strip(),
        )
        return {**result, "portfolio_holding": st.holding_ticker(state, symbol) is not None}

    return [get_company_news, search_company_news, research_company_development]
