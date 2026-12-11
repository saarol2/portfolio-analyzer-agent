"""Provider-neutral company news contracts and Yahoo Finance normalization."""

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Mapping, Protocol


@dataclass(frozen=True)
class NewsArticle:
    article_id: str
    provider_symbol: str
    title: str
    summary: str | None
    publisher: str | None
    published_at: datetime | None
    url: str | None
    related_symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompanyNews:
    provider_symbol: str
    articles: tuple[NewsArticle, ...]
    source: str
    fetched_at: datetime
    freshness_window_days: int | None = None
    warnings: tuple[str, ...] = ()


class NewsProvider(Protocol):
    def get_company_news(self, provider_symbol: str) -> CompanyNews:
        """Return normalized, date-verified recent news for a resolved symbol."""


class NewsDataError(RuntimeError):
    """Raised when a provider returns unusable company news."""


class NewsUnavailable(NewsDataError):
    """Raised when no usable news is available for a company."""


class _YahooNewsTicker(Protocol):
    @property
    def news(self) -> list[dict[str, object]]: ...


class YahooFinanceNewsProvider:
    """Fetch recent Yahoo articles, limited to five within the last 30 days by default."""

    def __init__(
        self,
        ticker_factory: Callable[[str], _YahooNewsTicker] | None = None,
        *,
        article_limit: int = 5,
        max_age_days: int = 30,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if article_limit < 1:
            raise ValueError("News article limit must be positive.")
        if max_age_days < 1:
            raise ValueError("News freshness window must be positive.")
        import yfinance

        self._ticker_factory = ticker_factory or yfinance.Ticker
        self._yahoo_exception = yfinance.exceptions.YFException
        self._article_limit = article_limit
        self._max_age_days = max_age_days
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def get_company_news(self, provider_symbol: str) -> CompanyNews:
        symbol = provider_symbol.strip()
        if not symbol:
            raise ValueError("A Yahoo Finance symbol is required.")

        try:
            raw_articles = self._ticker_factory(symbol).news
        except (self._yahoo_exception, TimeoutError, OSError) as error:
            raise NewsUnavailable(
                f"Yahoo Finance could not retrieve news for {symbol!r}: {error}"
            ) from error

        if not isinstance(raw_articles, list):
            raise NewsDataError(
                f"Yahoo Finance returned an invalid news payload for {symbol!r}."
            )
        fetched_at = _as_utc(self._clock())
        if not raw_articles:
            return CompanyNews(
                provider_symbol=symbol,
                articles=(),
                source="Yahoo Finance via yfinance",
                fetched_at=fetched_at,
                freshness_window_days=self._max_age_days,
                warnings=(
                    f"No news articles were returned for {symbol!r} within the "
                    f"last {self._max_age_days} days.",
                ),
            )

        cutoff = fetched_at - timedelta(days=self._max_age_days)
        warnings: list[str] = []
        articles: list[NewsArticle] = []
        seen_ids: set[str] = set()
        stale_count = 0
        undated_count = 0
        future_count = 0
        for index, raw_article in enumerate(raw_articles):
            article = _normalize_article(
                raw_article,
                provider_symbol=symbol,
                index=index,
                warnings=warnings,
            )
            if article is None:
                continue
            if article.published_at is None:
                undated_count += 1
                continue
            if article.published_at < cutoff:
                stale_count += 1
                continue
            if article.published_at > fetched_at:
                future_count += 1
                continue
            if article.article_id in seen_ids:
                continue
            seen_ids.add(article.article_id)
            articles.append(article)
            if len(articles) == self._article_limit:
                break

        if stale_count:
            warnings.append(
                f"Excluded {stale_count} article(s) older than "
                f"{self._max_age_days} days."
            )
        if undated_count:
            warnings.append(
                f"Excluded {undated_count} article(s) without a usable "
                "publication date."
            )
        if future_count:
            warnings.append(
                f"Excluded {future_count} future-dated article(s)."
            )

        if not articles:
            details: list[str] = []
            if stale_count:
                details.append(
                    f"{stale_count} article(s) were older than "
                    f"{self._max_age_days} days"
                )
            if undated_count:
                details.append(
                    f"{undated_count} article(s) had no usable publication date"
                )
            if future_count:
                details.append(f"{future_count} article(s) had future dates")
            detail = "; ".join(details) or "No usable articles were returned"
            warnings.insert(
                0,
                f"No news articles for {symbol!r} were published within the "
                f"last {self._max_age_days} days. {detail}.",
            )

        return CompanyNews(
            provider_symbol=symbol,
            articles=tuple(articles),
            source="Yahoo Finance via yfinance",
            fetched_at=fetched_at,
            freshness_window_days=self._max_age_days,
            warnings=tuple(warnings),
        )


def _normalize_article(
    raw_article: object,
    *,
    provider_symbol: str,
    index: int,
    warnings: list[str],
) -> NewsArticle | None:
    if not isinstance(raw_article, dict):
        warnings.append(f"Skipped malformed news item {index + 1} for {provider_symbol}.")
        return None

    content = raw_article.get("content")
    if not isinstance(content, dict):
        content = raw_article

    title = _optional_text(content.get("title"))
    if title is None:
        warnings.append(f"Skipped news item {index + 1} without a title.")
        return None

    raw_id = _optional_text(raw_article.get("id")) or _optional_text(
        raw_article.get("uuid")
    )
    article_id = f"{provider_symbol}:{raw_id or index}"

    raw_publisher = content.get("provider", raw_article.get("publisher"))
    publisher = (
        _optional_text(raw_publisher.get("displayName"))
        or _optional_text(raw_publisher.get("name"))
        if isinstance(raw_publisher, dict)
        else _optional_text(raw_publisher)
    )

    raw_url = content.get("canonicalUrl") or content.get("clickThroughUrl")
    if raw_url is None:
        raw_url = raw_article.get("link")
    url = (
        _optional_text(raw_url.get("url"))
        if isinstance(raw_url, dict)
        else _optional_text(raw_url)
    )

    raw_published_at = content.get("pubDate") or raw_article.get(
        "providerPublishTime"
    )
    published_at = _parse_published_at(raw_published_at)
    if published_at is None:
        warnings.append(f"News item {article_id} has no usable publication date.")
    if url is None:
        warnings.append(f"News item {article_id} has no source URL.")

    raw_summary = _optional_text(content.get("summary")) or _optional_text(
        content.get("description")
    )
    related_symbols = _related_symbols(content, raw_article)

    return NewsArticle(
        article_id=article_id,
        provider_symbol=provider_symbol,
        title=title,
        summary=raw_summary,
        publisher=publisher,
        published_at=published_at,
        url=url,
        related_symbols=related_symbols,
    )


def _related_symbols(
    content: Mapping[str, object],
    raw_article: Mapping[str, object],
) -> tuple[str, ...]:
    finance = content.get("finance")
    if not isinstance(finance, dict):
        finance = raw_article.get("finance")
    tickers = (
        finance.get("stockTickers")
        if isinstance(finance, dict)
        else raw_article.get("relatedTickers")
    )
    if not isinstance(tickers, list):
        return ()

    symbols: list[str] = []
    for ticker in tickers:
        value = ticker.get("symbol") if isinstance(ticker, dict) else ticker
        symbol = _optional_text(value)
        if symbol is not None and symbol not in symbols:
            symbols.append(symbol)
    return tuple(symbols)


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _parse_published_at(value: object) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, datetime.min.time())
    elif isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            return None
        try:
            parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        except ValueError:
            return None
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            return None
        timestamp = value / 1000 if abs(value) >= 1_000_000_000_000 else value
        try:
            parsed = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    else:
        return None

    return _as_utc(parsed)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
