"""Tools owned by the News Analyst."""

from typing import Callable

from google.adk.tools import ToolContext

from ..data_service import MarketDataService
from ..news import CompanyNews, NewsDataError
from . import state as st


def serialize_news(company: CompanyNews) -> dict[str, object]:
    return {
        "provider_symbol": company.provider_symbol,
        "source": company.source,
        "freshness_window_days": company.freshness_window_days,
        "articles": [
            {
                "article_id": a.article_id,
                "title": a.title,
                "summary": a.summary,
                "publisher": a.publisher,
                "published_at": a.published_at.isoformat() if a.published_at else None,
                "url": a.url,
                "related_symbols": list(a.related_symbols),
            }
            for a in company.articles
        ],
        "warnings": list(company.warnings),
    }


def make_news_tools(data: MarketDataService) -> list[Callable]:
    def get_company_news(symbols: list[str], tool_context: ToolContext) -> dict:
        """Retrieve recent Yahoo Finance news articles for companies.

        Returns up to five recent articles per company with title, summary,
        publisher, publication time, link and related tickers. Failures are
        reported per company in `failed`; the other companies still return.

        Args:
            symbols: Portfolio symbols (e.g. "NOVO-B") or Yahoo tickers.
                Pass an empty list for news on every portfolio holding.
        """
        state = tool_context.state
        if not symbols:
            symbols = list(st.load_provider_symbols(state).values())
        conversation_id = state[st.CONVERSATION_ID]
        companies: list[dict] = []
        retrieval: list[dict] = []
        failed: list[dict] = []
        for symbol in symbols:
            ticker = st.resolve_symbol(state, symbol)
            try:
                result = data.get_news(conversation_id, ticker)
            except NewsDataError as error:
                failed.append({"symbol": ticker, "message": str(error)})
                continue
            companies.append(serialize_news(result.value))
            retrieval.append({"symbol": ticker, **result.metadata()})
        return {
            "status": "ok" if companies else "error",
            "companies": companies,
            "data_retrieval": retrieval,
            "failed": failed,
        }

    return [get_company_news]
