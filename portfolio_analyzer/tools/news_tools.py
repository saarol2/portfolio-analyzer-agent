"""Tools owned by the News Analyst."""

import re
from typing import Callable

from google.adk.tools import ToolContext

from ..data.fundamentals import FundamentalsError
from ..data.news import CompanyNews, NewsArticle, NewsDataError
from ..data.service import MarketDataService
from . import state as st
from .financial_tools import name_matches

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


def classify_article(title: str | None, summary: str | None) -> dict[str, str]:
    """Keyword-based hint about what kind of item an article is and whether it is likely to matter.

    It is a heuristic to help prioritise, not a judgement: the analyst must still read the
    article text and explain why a development matters."""
    text = f"{title or ''} {summary or ''}".lower()
    if any(word in text for word in _OPINION):
        evidence, topic, hint = "analyst_opinion", "analyst commentary, rating or stock-picking", "low"
    else:
        topic = next((name for name, words in _MATERIAL if any(w in text for w in words)), "general")
        speculative = any(word in text for word in _SPECULATIVE)
        evidence = "speculative" if speculative else ("reported" if topic != "general" else "unclear")
        hint = "check" if speculative else ("likely_material" if topic != "general" else "low")
    return {
        "evidence_type_hint": evidence,
        "topic_hint": topic,
        "materiality_hint": hint,
        "note": "Keyword heuristic only; confirm from the text and explain why it matters, or omit it.",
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
    return {
        "article_id": article.article_id,
        "title": article.title or None,
        "summary": article.summary,
        "publisher": article.publisher,
        "published_at": article.published_at.isoformat() if article.published_at else None,
        "url": article.url,
        "related_symbols": list(article.related_symbols),
        "missing_metadata": missing,
        "assessment": classify_article(article.title, article.summary),
        "citation": f"{headline} — {article.publisher or 'publisher not provided'}, {published}",
    }


def serialize_news(company: CompanyNews) -> dict[str, object]:
    return {
        "provider_symbol": company.provider_symbol,
        "source": company.source,
        "freshness_window_days": company.freshness_window_days,
        "articles": [_article(a) for a in company.articles],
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
        companies: list[dict] = []
        retrieval: list[dict] = []
        failed: list[dict] = []
        for symbol in symbols:
            ticker = st.holding_ticker(state, symbol)
            if ticker is None:
                failed.append({"symbol": symbol, "message": "Not a holding in this portfolio."})
                continue
            try:
                result = data.get_news(conversation_id, ticker)
            except NewsDataError as error:
                failed.append({"symbol": ticker, "message": str(error)})
                continue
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

    return [get_company_news, search_company_news]
