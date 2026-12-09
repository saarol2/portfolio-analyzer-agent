"""Tools owned by the News Analyst."""

from typing import Callable

from google.adk.tools import ToolContext

from ..data.news import CompanyNews, NewsArticle, NewsDataError
from ..data.service import MarketDataService
from . import state as st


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

    return [get_company_news]
