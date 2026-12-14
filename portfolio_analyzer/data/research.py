"""Web research: find sources, fetch them and pull out the relevant passages.

This module only retrieves and ranks evidence; it never calculates financial
figures. Every source it returns was actually fetched, so a citation can always
be traced to real text. Sources are tiered:

1. official filings and reports (SEC filings, regulators, annual/interim reports
   on the company's own domain or IR platform)
2. official earnings releases, company IR pages and release wires
3. financial news and independent analysis
"""

import http.client
import ipaddress
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from typing import Any, Protocol, Sequence
from urllib.parse import quote, urljoin, urlparse, urlsplit, urlunsplit

logging.getLogger("pypdf").setLevel(logging.CRITICAL)

USER_AGENT = "Mozilla/5.0 (compatible; portfolio-analyzer-course-project)"
MAX_DOWNLOAD_BYTES = 35_000_000
MAX_PDF_PAGES = 300
PDF_TIME_BUDGET_SECONDS = 18
MAX_SOURCES = 4
MAX_FETCH_ATTEMPTS = 6
MAX_LINKS_FOLLOWED = 2
MAX_QUERIES = 7
SEARCH_BUDGET_SECONDS = 20
TASK_BUDGET_SECONDS = 50
MAX_TOPICS_PER_COMPANY_TURN = 3
MAX_CUMULATIVE_RESEARCH_SECONDS = 110.0
PASSAGES_PER_SOURCE = 3
PASSAGE_CHARS = 800

EVIDENCE_LABELS = {"confirmed": "CONFIRMED", "plausible": "INTERPRETATION", "unconfirmed": "UNVERIFIED HYPOTHESIS"}
TIER_LABELS = {1: "official filing or report", 2: "official release, IR page or earnings material", 3: "news or analysis"}


class ResearchError(RuntimeError):
    """Raised when a search or page fetch fails."""


class PermanentResearchError(ResearchError):
    """Non-recoverable failure (invalid URL, HTTP 4xx, unsupported type, unreadable PDF): never retried."""


class TransientResearchError(ResearchError):
    """Temporary network/server failure (timeout, 429/5xx, reset): eligible for bounded retry."""


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""


@dataclass(frozen=True)
class Page:
    """A document that was actually opened. PDF text separates pages with ``\\f``."""

    url: str
    title: str
    text: str
    published_at: date | None
    fetched_at: datetime
    links: tuple[tuple[str, str], ...] = ()
    pages_read: int | None = None
    pages_total: int | None = None
    date_source: str = ""


class ResearchClient(Protocol):
    def search(self, query: str, max_results: int = 5) -> list[SearchHit]: ...

    def fetch(self, url: str) -> Page: ...


@dataclass
class Passage:
    id: str
    text: str
    explanatory: bool
    matched_causes: list[str]
    page: int | None = None


@dataclass
class Source:
    id: str
    url: str
    title: str
    tier: int
    kind: str
    published_at: date | None
    retrieved_at: datetime
    passages: list[Passage] = field(default_factory=list)
    publisher: str = ""
    date_source: str = ""
    document_pages: str = ""

    @property
    def citation(self) -> str:
        published = self.published_at.isoformat() if self.published_at else "publication date not provided"
        publisher = self.publisher or (urlparse(self.url).hostname or "").removeprefix("www.")
        title = re.sub(r"(?:Arrow (?:up|down))+", "", self.title or "").strip()[:110] or self.url
        return f"[{title}]({self.url}) — {publisher}, {self.kind}, {published}"


@dataclass
class Evidence:
    topic: str
    sources: list[Source]
    queries: list[str]
    failed: list[dict[str, str]]
    searches_failed: list[str]
    not_attempted: list[dict[str, str]] = field(default_factory=list)
    followed_links: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    timed_out: bool = False
    partial: bool = False
    reused_from_cache: bool = False
    stats: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# text extraction & URL validation


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "form", "iframe"}
    _BLOCK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table", "td", "th"}
    _DATE_KEYS = {"article:published_time", "og:article:published_time", "datepublished", "date", "pubdate", "dc.date", "dc.date.issued"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self.published: str | None = None
        self.links: list[tuple[str, str]] = []
        self._skip_depth = 0
        self._in_title = False
        self._href: str | None = None
        self._anchor: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "title":
            self._in_title = True
        if tag == "a" and attributes.get("href"):
            self._href, self._anchor = attributes["href"], []
        if tag == "meta" and self.published is None:
            key = (attributes.get("property") or attributes.get("name") or attributes.get("itemprop") or "").lower()
            if key in self._DATE_KEYS:
                self.published = attributes.get("content")
        if tag == "time" and self.published is None and attributes.get("datetime"):
            self.published = attributes["datetime"]
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._anchor).split())))
            self._href = None
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._href is not None:
            self._anchor.append(data)
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.parts.append(data)


def parse_date(value: str | None) -> date | None:
    match = re.match(r"\s*(\d{4})-(\d{2})-(\d{2})", value or "")
    if not match:
        return None
    try:
        return date(*(int(g) for g in match.groups()))
    except ValueError:
        return None


def extract_page(markup: str, base_url: str = "") -> tuple[str, str, date | None, list[tuple[str, str]]]:
    """Return ``(title, visible_text, published_date, absolute_links)``."""
    parser = _TextExtractor()
    parser.feed(markup)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(parser.parts))
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    published = parse_date(parser.published)
    if published is None:
        match = re.search(r'"datePublished"\s*:\s*"([^"]+)"', markup)
        published = parse_date(match.group(1)) if match else None
    links, seen = [], set()
    for href, anchor in parser.links:
        url = urljoin(base_url, href.strip()).split("#")[0]
        if url.startswith(("http://", "https://")) and url not in seen:
            seen.add(url)
            links.append((url, anchor))
    return re.sub(r"\s+", " ", parser.title).strip(), text, published, links


def extract_html(markup: str) -> tuple[str, str, date | None]:
    title, text, published, _ = extract_page(markup)
    return title, text, published


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _is_public_host(host: str) -> bool:
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    return all(
        not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast)
        for ip in map(ipaddress.ip_address, addresses)
    )


def _is_sec_host(host: str | None) -> bool:
    return _host_matches((host or "").lower(), "sec.gov")


def sec_user_agent(host: str | None) -> str | None:
    """SEC fair-access User-Agent from ``SEC_USER_AGENT`` env var, sent to SEC hosts only."""
    return (os.environ.get("SEC_USER_AGENT") or "").strip() or None if _is_sec_host(host) else None


_BINARY_EXTENSIONS = (
    ".zip", ".tar", ".gz", ".rar", ".7z", ".xls", ".xlsx", ".csv",
    ".doc", ".docx", ".ppt", ".pptx", ".png", ".jpg", ".jpeg", ".gif",
    ".webp", ".svg", ".ico", ".mp3", ".mp4", ".mov", ".avi", ".webm",
    ".exe", ".dmg", ".woff", ".woff2", ".ttf", ".css", ".js",
)
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_SEARCH_ENGINE_HOSTS = (
    "bing.com", "duckduckgo.com", "google.com", "googleadservices.com",
    "doubleclick.net", "googlesyndication.com", "yahoo.com",
)


def is_search_redirect(url: str) -> bool:
    """True for search-engine result wrappers and ad redirects."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = parsed.path.lower()
    return any(_host_matches(host, h) for h in _SEARCH_ENGINE_HOSTS) and (
        path.startswith(("/aclick", "/ck/", "/y.js", "/url", "/aclk", "/search"))
        or host.endswith(("adservices.com", "doubleclick.net", "googlesyndication.com"))
    )


def validate_and_normalize_url(url: str) -> tuple[str | None, str | None]:
    """Validate and safely percent-encode a URL; returns ``(normalized_url, None)`` or ``(None, reason)``."""
    if not isinstance(url, str):
        return None, "invalid URL: not a string"
    raw = url.strip()
    if not raw:
        return None, "invalid URL: empty"
    if _CONTROL_CHARS.search(raw):
        return None, f"invalid URL (contains control characters): {raw[:120]}"
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError as error:
        return None, f"invalid URL ({error}): {raw[:120]}"
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None, f"unsupported URL scheme or host: {raw[:120]}"
    if port is not None and not (1 <= port <= 65535):
        return None, f"invalid URL port {port}: {raw[:120]}"
    try:
        ascii_host = parts.hostname.encode("idna").decode("ascii")
    except UnicodeError:
        return None, f"invalid URL hostname: {parts.hostname}"
    netloc = f"{ascii_host}:{port}" if port is not None else ascii_host
    if parts.username:
        auth = quote(parts.username, safe="")
        if parts.password:
            auth += ":" + quote(parts.password, safe="")
        netloc = f"{auth}@{netloc}"
    path = quote(parts.path or "", safe="/:@!$&'()*+,;=-._~%")
    query = quote(parts.query or "", safe="/?:@!$&'()*+,;=-._~%=")
    normalized = urlunsplit((parts.scheme.lower(), netloc, path, query, ""))
    if is_search_redirect(normalized):
        return None, "rejected search-engine redirect or advert URL"
    if path.lower().endswith(_BINARY_EXTENSIONS):
        return None, "rejected non-document binary/media URL"
    return normalized, None


def _parse_pdf_date(value: object) -> date | None:
    match = re.match(r"D:(\d{4})(\d{2})(\d{2})", str(value or ""))
    return parse_date("-".join(match.groups())) if match else None


def _pdf_content(data: bytes, url: str, *, deadline: float | None = None) -> tuple[str, str, date | None, int, int]:
    """Extract PDF text with ``\\f`` page separators, bounded by page count and time budget."""
    import io
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PermanentResearchError(f"Could not read PDF {url}: it is password protected")
        total = len(reader.pages)
        pdf_deadline = time.monotonic() + PDF_TIME_BUDGET_SECONDS
        if deadline is not None:
            pdf_deadline = min(pdf_deadline, deadline)
        texts: list[str] = []
        for index, page in enumerate(reader.pages):
            if index >= MAX_PDF_PAGES or time.monotonic() > pdf_deadline:
                break
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                texts.append("")
        meta = reader.metadata
        title = str(getattr(meta, "title", "") or "").strip()
        published = _parse_pdf_date(getattr(meta, "creation_date_raw", None) or (meta or {}).get("/CreationDate"))
    except ResearchError:
        raise
    except Exception as error:
        raise PermanentResearchError(f"Could not read PDF {url}: {type(error).__name__}: {error}") from None
    if not "".join(texts).strip():
        raise PermanentResearchError(f"PDF {url} contains no extractable text (it may be scanned images)")
    return "\f".join(texts), title, published, len(texts), total


_DDGS_DNS_CONFIGURED = False


def _configure_ddgs_dns() -> None:
    """Prefer the OS DNS resolver in primp when available (avoids hickory-dns IPv6 timeouts on Windows)."""
    global _DDGS_DNS_CONFIGURED
    if _DDGS_DNS_CONFIGURED:
        return
    _DDGS_DNS_CONFIGURED = True
    try:
        import ddgs.http_client as hc
        import primp

        if getattr(hc.primp.Client, "_uses_system_dns", False):
            return
        orig_client = primp.Client
        orig_client(dns_resolver="system")  # verify support before wrapping

        def _system_dns_client(*args: Any, **kwargs: Any):
            kwargs.setdefault("dns_resolver", "system")
            return orig_client(*args, **kwargs)

        _system_dns_client._uses_system_dns = True  # type: ignore[attr-defined]
        hc.primp.Client = _system_dns_client  # type: ignore[assignment]
    except Exception:
        pass


class WebClient:
    """Keyless web search (via ``ddgs``) and polite page fetching."""

    SEARCH_BACKENDS: tuple[str, ...] = ("yahoo", "duckduckgo", "brave")
    _BACKEND_COOLDOWN_SECONDS: float = 120.0
    _EMPTY_BEFORE_FALLBACK: int = 2
    _FAILURES_BEFORE_COOLDOWN: int = 3

    def __init__(
        self,
        timeout: int = 12,
        *,
        search_timeout: int = 3,
        backends: Sequence[str] = SEARCH_BACKENDS,
    ) -> None:
        self._timeout = timeout
        self._search_timeout = search_timeout
        self._backends = tuple(backends) or self.SEARCH_BACKENDS
        self._search_sem = threading.Semaphore(2)
        self._cooldown_lock = threading.Lock()
        self._backend_cooldown: dict[str, float] = {}
        self._consecutive_empty: dict[str, int] = {}
        self._consecutive_failures: dict[str, int] = {}
        self._proven_backends: set[str] = set()

    def _ordered_backends(self) -> list[str]:
        now = time.monotonic()
        with self._cooldown_lock:
            active = [b for b in self._backends if now >= self._backend_cooldown.get(b, 0.0)]
        return active or list(self._backends)

    def _record_backend_failure(self, backend: str) -> None:
        with self._cooldown_lock:
            if backend in self._proven_backends:
                return  # never ban a backend that has already returned live results
            count = self._consecutive_failures.get(backend, 0) + 1
            self._consecutive_failures[backend] = count
            if count >= self._FAILURES_BEFORE_COOLDOWN:
                self._backend_cooldown[backend] = time.monotonic() + self._BACKEND_COOLDOWN_SECONDS

    def search(
        self, query: str, max_results: int = 5, *, deadline: float | None = None, retry_counter: list[int] | None = None
    ) -> list[SearchHit]:
        try:
            from ddgs import DDGS
        except ImportError as error:
            raise PermanentResearchError(
                f"Web search is unavailable: the 'ddgs' package is not installed ({error})"
            ) from None
        _configure_ddgs_dns()

        with self._search_sem:
            last_error: Exception | None = None
            had_clean_empty = False
            attempt_count = 0
            for index, backend in enumerate(self._ordered_backends()):
                # Primary backend gets one fast retry with a fresh client (primp intermittently hangs on IPv6/TLS).
                max_attempts = 2 if index == 0 else 1
                stop_backends = False
                for _attempt in range(max_attempts):
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.5:
                            if had_clean_empty:
                                return []
                            raise TransientResearchError(f"Search budget expired before query {query!r}")
                        req_timeout = max(2, min(self._search_timeout, int(remaining)))
                    else:
                        req_timeout = self._search_timeout

                    if attempt_count > 0 and retry_counter is not None:
                        retry_counter[0] += 1
                    attempt_count += 1

                    backend_unsupported = False
                    try:
                        ddgs_client = DDGS(timeout=req_timeout)
                        try:
                            results = ddgs_client.text(query, max_results=max_results, backend=backend)
                        except TypeError as error:
                            if "backend" not in str(error):
                                raise
                            backend_unsupported = True
                            results = ddgs_client.text(query, max_results=max_results)
                    except (ValueError, TypeError) as error:
                        raise PermanentResearchError(f"Search failed for {query!r}: {type(error).__name__}: {error}") from None
                    except Exception as error:
                        msg = str(error).lower()
                        if "no results found" in msg:
                            had_clean_empty = True
                            with self._cooldown_lock:
                                self._consecutive_failures[backend] = 0
                                if "site:" in query.lower():
                                    return []
                                empty_streak = self._consecutive_empty.get(backend, 0) + 1
                                self._consecutive_empty[backend] = empty_streak
                            if (
                                backend_unsupported
                                or empty_streak < self._EMPTY_BEFORE_FALLBACK
                                or (deadline is not None and deadline - time.monotonic() <= 4.0)
                            ):
                                return []
                            break  # try next backend
                        if any(tok in msg for tok in ("timed out", "timeout", "429", "403")):
                            self._record_backend_failure(backend)
                        last_error = error
                        if backend_unsupported:
                            stop_backends = True
                            break
                        continue

                    hits = [
                        SearchHit(r.get("title", ""), str(r["href"]), r.get("body", ""))
                        for r in (results or ())
                        if str(r.get("href", "")).startswith(("http://", "https://")) and not is_search_redirect(str(r["href"]))
                    ]
                    if hits:
                        with self._cooldown_lock:
                            self._proven_backends.add(backend)
                            self._consecutive_empty[backend] = 0
                            self._consecutive_failures[backend] = 0
                        return hits
                    had_clean_empty = True
                    with self._cooldown_lock:
                        self._consecutive_failures[backend] = 0
                    if backend_unsupported:
                        return []
                    break
                if stop_backends:
                    break

            if had_clean_empty:
                return []
            raise TransientResearchError(f"Search failed for {query!r}: {type(last_error).__name__}: {last_error}")

    def fetch(
        self, url: str, *, deadline: float | None = None, retry_counter: list[int] | None = None
    ) -> Page:
        normalized, rejection = validate_and_normalize_url(url)
        if normalized is None:
            raise PermanentResearchError(f"Unsupported URL: {url} ({rejection})")
        parsed = urlparse(normalized)
        if not _is_public_host(parsed.hostname or ""):
            raise PermanentResearchError(f"Refusing to fetch a non-public address: {parsed.hostname}")

        request = urllib.request.Request(
            normalized,
            headers={
                "User-Agent": sec_user_agent(parsed.hostname) or USER_AGENT,
                "Accept": "text/html,application/pdf,*/*;q=0.5",
            },
        )
        body, content_type = self._download(request, normalized, parsed.hostname, deadline, retry_counter)
        if len(body) > MAX_DOWNLOAD_BYTES:
            raise PermanentResearchError(
                f"{normalized} is larger than the {MAX_DOWNLOAD_BYTES // 1_000_000} MB download limit"
            )
        now = datetime.now(timezone.utc)
        if body[:5] == b"%PDF-" or "pdf" in content_type or normalized.lower().split("?")[0].endswith(".pdf"):
            text, title, published, read, total = _pdf_content(body, normalized, deadline=deadline)
            return Page(
                normalized, title, text, published, now,
                pages_read=read, pages_total=total, date_source="PDF metadata" if published else "",
            )
        if "text/plain" in content_type:
            raw_text = body.decode("utf-8", errors="replace")
            text = "\n".join(line.strip() for line in raw_text.splitlines() if line.strip())
            return Page(normalized, "", text, None, now)
        if any(kind in content_type for kind in ("html", "text", "xml")):
            title, text, published, links = extract_page(body.decode("utf-8", errors="replace"), normalized)
            return Page(
                normalized, title, text, published, now,
                links=tuple(links), date_source="page metadata" if published else "",
            )
        raise PermanentResearchError(f"Unsupported content type {content_type!r} at {normalized}")

    def _download(
        self,
        request: urllib.request.Request,
        url: str,
        hostname: str | None,
        deadline: float | None,
        retry_counter: list[int] | None,
    ) -> tuple[bytes, str]:
        can_retry = lambda attempt: attempt == 0 and (deadline is None or deadline - time.monotonic() > 2.0)  # noqa: E731
        for attempt in range(2):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.5:
                    raise TransientResearchError(f"Timed out before fetching {url}")
                req_timeout = min(float(self._timeout), max(1.0, remaining))
            else:
                req_timeout = float(self._timeout)
            if attempt > 0:
                if retry_counter is not None:
                    retry_counter[0] += 1
                time.sleep(0.35)
            try:
                with urllib.request.urlopen(request, timeout=req_timeout) as response:
                    return response.read(MAX_DOWNLOAD_BYTES + 1), response.headers.get("Content-Type", "").lower()
            except urllib.error.HTTPError as error:
                hint = (
                    " (SEC EDGAR refuses undeclared clients: set SEC_USER_AGENT in .env to "
                    "'Your Name your.email@example.com')"
                    if error.code == 403 and _is_sec_host(hostname) and not os.environ.get("SEC_USER_AGENT")
                    else ""
                )
                msg = f"Could not fetch {url}: {type(error).__name__}: {error}{hint}"
                if error.code in _TRANSIENT_HTTP_CODES:
                    if can_retry(attempt):
                        continue
                    raise TransientResearchError(msg) from None
                raise PermanentResearchError(msg) from None
            except (http.client.InvalidURL, UnicodeEncodeError, ValueError) as error:
                raise PermanentResearchError(f"Invalid URL {url}: {type(error).__name__}: {error}") from None
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as error:
                msg = f"Could not fetch {url}: {type(error).__name__}: {error}"
                reason = str(getattr(error, "reason", error)).lower()
                if "getaddrinfo" in reason or "name or service not known" in reason:
                    raise PermanentResearchError(msg) from None
                if can_retry(attempt):
                    continue
                raise TransientResearchError(msg) from None
        raise TransientResearchError(f"Could not fetch {url}")


# --------------------------------------------------------------------------
# source tiers, passage selection & evidence assessment

_WIRES = ("globenewswire.com", "businesswire.com", "prnewswire.com", "cision.com", "mfn.se", "q4cdn.com", "newsweb.oslobors.no")
_REGULATORS = ("federalreserve.gov", "fdic.gov", "occ.gov", "ecb.europa.eu", "eba.europa.eu", "bis.org", "fi.se", "finanssivalvonta.fi")
_REPORT_WORDS = (
    "annual report", "annual and sustainability report", "10-k", "10k", "10-q", "10q", "20-f", "form 10",
    "interim report", "quarterly report", "half-year report", "half year report", "year-end report",
    "year end report", "financial statements", "arsredovisning", "årsredovisning", "bokslutskommuniké", "tilinpäätös",
)
_EARNINGS_WORDS = (
    "earnings release", "earnings results", "financial supplement", "quarterly results", "results",
    "press release", "presentation", "shareholder letter", "financial report", "earnings",
    "fourth quarter", "third quarter", "second quarter", "first quarter",
)
_TRANSCRIPT_WORDS = ("transcript", "earnings call")
_LEGAL = {"inc", "corp", "corporation", "company", "ltd", "limited", "plc", "group", "holding", "holdings", "publ", "the", "class", "ser"}


def names_company(text: str, company: str) -> bool:
    """True when the page mentions the company (guards against look-alike results)."""
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", company) if len(w) >= 4 and w.lower() not in _LEGAL]
    lowered = text.lower()
    return not words or any(w in lowered for w in words)


def registered_domain(website: str | None) -> str | None:
    host = (urlparse(website or "").hostname or "").lower().removeprefix("www.")
    return host or None


def _normalize_label(text: str) -> str:
    return re.sub(r"[\s\-_/+.%]+", " ", text.lower())


def classify_source(url: str, title: str, company_domain: str | None) -> tuple[int, str]:
    """Return ``(tier, kind)`` where tier 1 is best."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    label = _normalize_label(f"{title} {url}")
    has_word = lambda words: any(_normalize_label(w) in label for w in words)  # noqa: E731

    if _host_matches(host, "sec.gov"):
        return 1, "SEC filing"
    if any(_host_matches(host, r) for r in _REGULATORS):
        return 1, "regulator publication"
    if company_domain and _host_matches(host, company_domain):
        if has_word(_REPORT_WORDS):
            return 1, "company annual/interim report"
        if has_word(_TRANSCRIPT_WORDS):
            return 2, "company earnings call material"
        if has_word(("earnings release", "earnings supplement", "earnings press release", "earnings presentation", "financial supplement", "quarterly results")):
            return 2, "company earnings release"
        return 2, "company investor material"
    if any(_host_matches(host, w) for w in _WIRES):
        if has_word(_REPORT_WORDS):
            return 1, "company annual/interim report (hosted on an investor-relations platform)"
        if host.endswith("q4cdn.com") and has_word(_TRANSCRIPT_WORDS):
            return 2, "company earnings call transcript (hosted on an investor-relations platform)"
        return 2, "company release (distribution service)"
    if has_word(_TRANSCRIPT_WORDS):
        return 3, "earnings call transcript or summary (third party)"
    return 3, "news or analysis"


def publisher_name(url: str, kind: str, company: str) -> str:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    if _host_matches(host, "sec.gov"):
        return "U.S. Securities and Exchange Commission"
    if kind.startswith("company") and "distribution" not in kind:
        return company
    return host


def period_relevance(url: str, title: str, period: str) -> int:
    """Score how well a document's URL/title fits the requested reporting period."""
    label = _normalize_label(f"{title} {url}")
    score = 0
    years = set(re.findall(r"\b(20\d\d)\b", period))
    if years:
        score += 3 if any(y in label for y in years) else (-3 if re.search(r"\b20\d\d\b", label) else 0)
    quarter = re.search(r"\bq([1-4])\b|\b(first|second|third|fourth) quarter\b", period.lower())
    annual = not quarter or "full year" in period.lower() or "fiscal year" in period.lower()
    if annual and any(w in label for w in ("annual report", "10 k", "10k", "year end", "arsredovisning")):
        score += 2
    quarter_words = ["earnings release", "10 q", "10q", "interim", "quarterly", "financial supplement"]
    if quarter and quarter.group(1):
        quarter_words.append("q" + quarter.group(1))
    if quarter and any(w in label for w in quarter_words):
        score += 2
    return score


_EXPLANATORY = re.compile(
    r"\b(due to|driven by|primarily|mainly|as a result of|resulted from|attributable to|reflect(?:s|ing|ed)?|"
    r"increase[ds]? in|decrease[ds]? in|higher|lower|we expect|we invest(?:ed)?|investments? in|because)\b",
    re.IGNORECASE,
)
_CAUSAL = re.compile(
    r"\b(due to|driven by|as a result of|resulted? (?:from|in)|attributable to|because|caused by|primarily|mainly|"
    r"(?:negatively|positively|adversely|favourably|favorably)? ?impacted by|was the result of|were the result of|"
    r"primarily the result of|owing to|on account of)\b",
    re.IGNORECASE,
)
_HEDGED = re.compile(
    r"\b(uncertaint\w*|may|might|could|would|assum\w*|estimate[sd]?|expect(?:s|ed)?|forecast\w*|outlook|guidance|"
    r"plans? to|will|risks?|if)\b",
    re.IGNORECASE,
)


def _stem(word: str) -> str:
    word = word.lower()
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def _tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text)}


def mentions(text: str, phrase: str) -> bool:
    wanted = _tokens(phrase)
    return bool(wanted) and wanted <= _tokens(text)


def connects(passage: str, cause: str, topic: str = "") -> bool:
    """True if one unhedged sentence names ``cause`` with an explicit causal connector in a passage about ``topic``."""
    topic_words = {w for w in _tokens(topic) if len(w) > 3}
    if topic_words and not topic_words & _tokens(passage):
        return False
    return any(
        mentions(sentence, cause) and _CAUSAL.search(sentence) and not _HEDGED.search(sentence)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage)
    )


def _narrative(window: str) -> bool:
    words = re.findall(r"[A-Za-z]{3,}", window)
    digits = sum(c.isdigit() for c in window)
    return len(words) >= 12 and digits / max(len(window), 1) < 0.12


def _sentences(text: str) -> list[tuple[int | None, str]]:
    paged = "\f" in text
    return [
        (number if paged else None, sentence.strip())
        for number, chunk in enumerate(text.split("\f"), 1)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", chunk)
        if len(sentence.strip()) > 25
    ]


def select_passages_paged(
    text: str, topic: str, causes: Sequence[str], limit: int = PASSAGES_PER_SOURCE
) -> list[tuple[str, bool, list[str], int | None]]:
    """Select verbatim passages ``(text, explanatory, matched_causes, pdf_page)`` relevant to ``topic`` and ``causes``."""
    items = _sentences(text)
    sentence_tokens = [_tokens(sentence) for _, sentence in items]
    cause_tokens = {c: _tokens(c) for c in causes}
    topic_words = {w for w in _tokens(topic) if len(w) > 3}
    relevant = topic_words.union(*cause_tokens.values())
    scored: list[tuple[int, int, str, bool, list[str], bool, int | None]] = []
    for index in range(len(items)):
        if not sentence_tokens[index] & relevant:
            continue
        start = index - 1 if index and items[index - 1][0] == items[index][0] else index
        union = set().union(*sentence_tokens[start:index + 3])
        candidates = [c for c, wanted in cause_tokens.items() if wanted and wanted <= union]
        topic_hits = len(topic_words & union)
        if not candidates and topic_hits < 2:
            continue
        window = " ".join(sentence for _, sentence in items[start:index + 3])[:PASSAGE_CHARS]
        matched = [c for c in candidates if mentions(window, c)]
        if not matched and topic_hits < 2:
            continue
        explanatory = bool(_EXPLANATORY.search(window))
        narrative = _narrative(window)
        score = topic_hits + 3 * len(matched) + (2 if explanatory else 0) + (1 if re.search(r"\d", window) else 0) + (2 if narrative else 0)
        if score >= 4:
            scored.append((score, index, window, explanatory, matched, narrative, items[index][0]))
    limit = min(max(limit, 2 * len(causes)), 8)
    ranked = sorted(scored, key=lambda s: (-s[0], s[1]))
    chosen: list[tuple[str, bool, list[str], int | None]] = []
    used: list[int] = []

    def take(entry) -> bool:
        _, index, window, explanatory, matched, _, page = entry
        if len(chosen) >= limit or any(abs(index - other) < 3 for other in used):
            return False
        used.append(index)
        chosen.append((window, explanatory, matched, page))
        return True

    for cause in causes:
        if not any(cause in matched for _, _, matched, _ in chosen):
            next((e for e in ranked if cause in e[4] and take(e)), None)
    for cause in causes:
        next((e for e in ranked if cause in e[4] and e[5] and take(e)), None)
    for entry in ranked:
        if len(chosen) >= limit:
            break
        take(entry)
    return chosen


def select_passages(text: str, topic: str, causes: Sequence[str], limit: int = PASSAGES_PER_SOURCE) -> list[tuple[str, bool, list[str]]]:
    return [(window, explanatory, matched) for window, explanatory, matched, _ in select_passages_paged(text, topic, causes, limit)]


def assess_evidence(sources: Sequence[Source], causes: Sequence[str], topic: str = "") -> dict[str, object]:
    """Deterministic assessment of how strongly retrieved sources support each candidate cause."""
    passages = [(s, p) for s in sources for p in s.passages]
    if not passages:
        strength = "none"
    elif any(s.tier <= 2 and p.explanatory for s, p in passages):
        strength = "supported"
    else:
        strength = "limited"
    support = {}
    for cause in causes:
        hits = [(s, p) for s, p in passages if mentions(p.text, cause)]
        official_hits = [(s, p) for s, p in hits if s.tier <= 2]
        stated = [p.id for s, p in official_hits if re.search(r"\d", p.text)]
        max_label = (
            "confirmed" if any(s.tier <= 2 and connects(p.text, cause, topic) for s, p in hits)
            else "plausible" if hits else "unconfirmed"
        )
        support[cause] = {
            "fact_support": (
                "stated_in_official_source" if stated
                else "mentioned_in_official_source_without_figures" if official_hits
                else "mentioned_in_news_or_analysis_only" if hits else "not_found"
            ),
            "official_passage_ids": [p.id for _, p in official_hits],
            "status": "mentioned_in_sources" if hits else "not_found_in_retrieved_sources",
            "passage_ids": [p.id for _, p in hits],
            "best_source_tier": min((s.tier for s, _ in hits), default=None),
            "max_supported_label": max_label,
            "evidence_label": EVIDENCE_LABELS[max_label],
        }
    official = sorted({s.url for s, _ in passages if s.tier <= 2})
    return {
        "strength": strength,
        "official_source_retrieved": bool(official),
        "official_source_urls": official,
        "source_mix": {TIER_LABELS[t]: len({s.url for s, _ in passages if s.tier == t}) for t in (1, 2, 3)},
        "cause_support": support,
    }


# --------------------------------------------------------------------------
# query building, topic/period normalization & reuse cache


def _query_period(period: str) -> tuple[str, bool]:
    """Return a concise ``(search_period, is_quarterly)`` pair for web search queries."""
    text = " ".join((period or "").strip().split())
    lower = text.lower()
    if not text or lower in {"latest", "latest reported quarter", "not determined", "period not determined"}:
        return "", "quarter" in lower
    q_match = re.search(r"\bq([1-4])\s*(20\d\d)\b|\b(20\d\d)\s*q([1-4])\b", lower)
    if q_match:
        q = q_match.group(1) or q_match.group(4)
        y = q_match.group(2) or q_match.group(3)
        return f"Q{q} {y}", True
    word_q = re.search(r"\b(first|second|third|fourth)\s+quarter\b.*?\b(20\d\d)\b", lower)
    if word_q:
        q_num = {"first": "1", "second": "2", "third": "3", "fourth": "4"}[word_q.group(1)]
        return f"Q{q_num} {word_q.group(2)}", True
    date_match = re.search(r"\b(20\d\d)-(\d{2})-\d{2}\b", lower)
    if date_match:
        y, m = date_match.group(1), int(date_match.group(2))
        if "quarter" in lower and "full year" not in lower:
            return f"Q{(m - 1) // 3 + 1} {y}", True
        return y, False
    year = re.search(r"\b(20\d\d)\b", lower)
    if year and any(w in lower for w in ("full year", "fiscal year", "fy", "trailing 12", "ttm")):
        return year.group(1), False
    quarterly = bool(re.search(r"\bq[1-4]\b|quarter", lower)) and "full year" not in lower
    return text, quarterly


def build_queries(company: str, domain: str | None, topic: str, period: str, causes: Sequence[str] = ()) -> list[str]:
    """Build prioritized search queries: official company/filing sources first, general news last."""
    short = " ".join(topic.split()[:6])
    q_period, quarterly = _query_period(period)
    year = re.search(r"\b(20\d\d)\b", q_period or period)
    raw: list[str] = []
    if domain:
        raw.append(f"{company} {short} {q_period} site:{domain}")
        raw.append(
            f"{company} {q_period} earnings release site:{domain}" if quarterly
            else f"{company} annual report {year.group(1) if year else q_period} site:{domain}"
        )
    raw.extend([
        f"{company} {'quarterly report 10-Q' if quarterly else 'annual report 10-K'} {q_period}",
        f"{company} {q_period} earnings release {short}",
        f"{company} {short} {q_period} site:sec.gov",
        f"{company} {q_period} earnings call transcript {short}",
        f"{company} {short} {q_period}",
    ])
    seen: set[str] = set()
    queries: list[str] = []
    for q in raw:
        cleaned = " ".join(q.split())
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            queries.append(cleaned)
    return queries[:MAX_QUERIES]


_TOPIC_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "about", "affecting",
    "why", "did", "does", "how", "what", "has", "have", "were", "was", "are", "its", "their",
    "increase", "increased", "increasing", "rise", "rising", "rose", "surge", "surging", "high",
    "higher", "growth", "decline", "declined", "declining", "decrease", "decreased", "fall",
    "falling", "fell", "drop", "deterioration", "low", "lower", "change", "changed", "changes",
    "shift", "impact", "impacts", "effect", "effects", "driver", "drivers", "factor", "factors",
    "reason", "reasons", "cause", "causes", "explain", "company", "financial", "development",
    "developments", "trend", "trends", "latest", "recent", "plan", "plans", "outlook", "versus",
    "relative", "vs", "to", "of", "in", "on", "at", "by", "or", "as", "an", "a",
})
_FINANCE_SYNONYMS: tuple[tuple[str, str], ...] = (
    (r"\bcapital\s+expenditures?\b", "capex"),
    (r"\bfree\s+cash\s+flows?\b", "fcf"),
    (r"\boperating\s+cash\s+flows?\b", "ocf"),
    (r"\bnet\s+income\b", "net_income"),
    (r"\boperating\s+income\b", "operating_income"),
    (r"\boperating\s+margins?\b", "operating_margin"),
    (r"\bnet\s+margins?\b", "net_margin"),
    (r"\bdata\s+cent(?:er|re)s?\b", "datacenter"),
    (r"\bshare\s+buybacks?\b", "buyback"),
)


def normalize_period(period: str) -> str:
    """Canonical reporting-period key so equivalent strings share cache entries while distinct periods stay separate."""
    text = " ".join((period or "").strip().lower().split())
    if not text or text in {"latest", "latest reported quarter", "not determined", "period not determined"}:
        return "latest"
    q_match = re.search(r"\bq([1-4])\s*(20\d\d)\b|\b(20\d\d)\s*q([1-4])\b", text)
    if q_match:
        q = q_match.group(1) or q_match.group(4)
        y = q_match.group(2) or q_match.group(3)
        return f"q{q}:{y}"
    word_q = re.search(r"\b(first|second|third|fourth)\s+quarter\b.*?\b(20\d\d)\b", text)
    if word_q:
        q_num = {"first": "1", "second": "2", "third": "3", "fourth": "4"}[word_q.group(1)]
        return f"q{q_num}:{word_q.group(2)}"
    fy_match = re.search(r"\b(20\d\d)\b", text)
    if fy_match and (any(w in text for w in ("full", "fiscal", "fy", "annual")) or text == fy_match.group(1)):
        return f"fy:{fy_match.group(1)}"
    return text


def normalize_topic_tokens(topic: str, causes: Sequence[str] = ()) -> frozenset[str]:
    """Canonical concept tokens for topic/cause overlap detection."""
    text = f"{topic} {' '.join(causes)}".lower()
    for pattern, replacement in _FINANCE_SYNONYMS:
        text = re.sub(pattern, f" {replacement} ", text)
    # General rule: join a word followed by a short version number (e.g. "tier 1" -> "tier1", "model 3" -> "model3").
    text = re.sub(r"\b([a-z]{3,})\s+(\d{1,2})\b", r"\1\2", text)
    tokens: set[str] = set()
    for word in re.findall(r"[a-z0-9_]+", text):
        if len(word) < 2:
            continue
        stemmed = word[:-1] if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is", "aws", "eps", "ops")) else word
        if stemmed not in _TOPIC_STOPWORDS and word not in _TOPIC_STOPWORDS:
            tokens.add(stemmed)
    return frozenset(tokens)


def topics_overlap(topic_a: str, causes_a: Sequence[str], topic_b: str, causes_b: Sequence[str]) -> bool:
    """True when two research requests for the same company & period investigate essentially the same topic."""
    core_a, core_b = normalize_topic_tokens(topic_a), normalize_topic_tokens(topic_b)
    if core_a and core_b:
        if core_a == core_b or len(core_a & core_b) / len(core_a | core_b) >= 0.60:
            return True
        smaller, larger = (core_a, core_b) if len(core_a) <= len(core_b) else (core_b, core_a)
        if smaller <= larger and (len(smaller) >= 2 or bool(smaller & {"capex", "fcf", "ocf"})):
            return True
    full_a, full_b = normalize_topic_tokens(topic_a, causes_a), normalize_topic_tokens(topic_b, causes_b)
    return bool(full_a and full_b and len(full_a & full_b) / len(full_a | full_b) >= 0.65)


@dataclass
class _Candidate:
    url: str
    title: str
    tier: int
    kind: str
    order: int
    relevance: int
    origin: str

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.tier, -self.relevance, self.order)


@dataclass
class _CachedPageEntry:
    page: Page | None
    error: str | None
    permanent: bool


@dataclass
class _CompletedTopic:
    topic: str
    causes: tuple[str, ...]
    evidence: Evidence


class ResearchCache:
    """Per-conversation, thread-safe cache for search queries, fetched pages, and company corpora."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._query_cache: dict[str, list[SearchHit]] = {}
        self._page_cache: dict[str, _CachedPageEntry] = {}
        self._corpus: dict[tuple[str, str], dict[str, tuple[_Candidate, Page]]] = {}
        self._topics: dict[tuple[str, str], list[_CompletedTopic]] = {}
        self._locks: dict[tuple[str, Any], threading.Lock] = {}

    def _key_lock(self, kind: str, key: Any) -> threading.Lock:
        with self._lock:
            return self._locks.setdefault((kind, key), threading.Lock())

    def topic_lock(self, ticker: str, period_key: str) -> threading.Lock:
        return self._key_lock("topic", (ticker.upper(), period_key))

    def get_query_hits(self, query: str) -> tuple[bool, list[SearchHit] | None, threading.Lock]:
        key = " ".join(query.lower().split())
        with self._lock:
            lock = self._locks.setdefault(("query", key), threading.Lock())
            if key in self._query_cache:
                return True, list(self._query_cache[key]), lock
            return False, None, lock

    def put_query_hits(self, query: str, hits: list[SearchHit]) -> None:
        key = " ".join(query.lower().split())
        with self._lock:
            self._query_cache[key] = list(hits)

    def get_page_entry(self, url: str) -> tuple[_CachedPageEntry | None, threading.Lock]:
        with self._lock:
            return self._page_cache.get(url), self._locks.setdefault(("page", url), threading.Lock())

    def put_page_entry(self, url: str, entry: _CachedPageEntry) -> None:
        if entry.page is not None or entry.permanent:
            with self._lock:
                self._page_cache[url] = entry

    def add_to_corpus(self, ticker: str, period_key: str, candidate: _Candidate, page: Page) -> None:
        if not ticker:
            return
        with self._lock:
            self._corpus.setdefault((ticker.upper(), period_key), {}).setdefault(candidate.url, (candidate, page))

    def get_corpus(self, ticker: str, period_key: str) -> list[tuple[_Candidate, Page]]:
        if not ticker:
            return []
        with self._lock:
            return list((self._corpus.get((ticker.upper(), period_key)) or {}).values())

    def find_overlapping_topic(
        self, ticker: str, period_key: str, topic: str, causes: Sequence[str]
    ) -> _CompletedTopic | None:
        if not ticker:
            return None
        with self._lock:
            entries = list(self._topics.get((ticker.upper(), period_key)) or ())
        return next((e for e in entries if topics_overlap(topic, causes, e.topic, e.causes)), None)

    def record_completed_topic(
        self, ticker: str, period_key: str, topic: str, causes: Sequence[str], evidence: Evidence
    ) -> None:
        if not ticker:
            return
        with self._lock:
            self._topics.setdefault((ticker.upper(), period_key), []).append(
                _CompletedTopic(topic=topic, causes=tuple(causes), evidence=evidence)
            )


class TurnResearchBudget:
    """Thread-safe per-turn budget capping distinct topics per company and cumulative research time."""

    def __init__(
        self,
        *,
        max_topics_per_company: int = MAX_TOPICS_PER_COMPANY_TURN,
        max_cumulative_seconds: float = MAX_CUMULATIVE_RESEARCH_SECONDS,
        per_task_seconds: float = TASK_BUDGET_SECONDS,
    ) -> None:
        self.max_topics_per_company = max_topics_per_company
        self.max_cumulative_seconds = max_cumulative_seconds
        self.per_task_seconds = per_task_seconds
        self._lock = threading.Lock()
        self._topics_by_company: dict[str, int] = {}
        self._cumulative_seconds = 0.0

    def remaining_for_task(self, ticker: str) -> tuple[float | None, str | None]:
        key = ticker.upper()
        with self._lock:
            count = self._topics_by_company.get(key, 0)
            if count >= self.max_topics_per_company:
                return None, (
                    f"Research topic limit reached for {key} ({count}/{self.max_topics_per_company} "
                    "distinct topics already investigated in this analysis)."
                )
            remaining = self.max_cumulative_seconds - self._cumulative_seconds
            if remaining < 5.0:
                return None, (
                    f"Cumulative research time budget reached ({self._cumulative_seconds:.1f}s / "
                    f"{self.max_cumulative_seconds:.0f}s used in this analysis)."
                )
            self._topics_by_company[key] = count + 1
            return min(self.per_task_seconds, remaining), None

    def record_elapsed(self, elapsed_s: float) -> None:
        with self._lock:
            self._cumulative_seconds += max(0.0, elapsed_s)


# --------------------------------------------------------------------------
# orchestration


def _empty_stats(**overrides: Any) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "search_s": 0.0,
        "search_queries": 0,
        "search_cache_hits": 0,
        "search_results": 0,
        "search_retries": 0,
        "urls_rejected": 0,
        "docs_fetched": 0,
        "docs_reused": 0,
        "docs_inspected": 0,
        "docs_rejected": 0,
        "topic_cache_hit": False,
        "fetch_retries": 0,
        "failure_reasons": [],
    }
    stats.update(overrides)
    return stats


def _enough_official(candidates: dict[str, _Candidate], queries_done: int) -> bool:
    documents = [c for c in candidates.values() if c.tier == 1 or (c.tier == 2 and urlparse(c.url).path.lower().endswith(".pdf"))]
    return len(documents) >= 2 and queries_done >= 2


def _links_to_follow(pages: Sequence[Page], domain: str | None, period: str, known: set[str]) -> list[_Candidate]:
    found: dict[str, _Candidate] = {}
    for page in pages:
        for raw_url, anchor in page.links:
            url, _ = validate_and_normalize_url(raw_url)
            if url is None or url in known or url in found:
                continue
            tier, kind = classify_source(url, anchor, domain)
            label = _normalize_label(f"{anchor} {url}")
            if tier > 2 or not any(_normalize_label(w) in label for w in (*_REPORT_WORDS, *_EARNINGS_WORDS)):
                continue
            relevance = period_relevance(url, anchor, period)
            if re.search(r"\b20\d\d\b", period) and relevance < 1:
                continue
            found[url] = _Candidate(url, anchor, tier, kind, len(found), relevance, "index page")
    return sorted(found.values(), key=lambda c: c.key)[:MAX_LINKS_FOLLOWED]


def _build_sources_from_records(
    records: list[tuple[_Candidate, Page, list]], *, company: str, failed: list[dict[str, str]]
) -> list[Source]:
    records.sort(key=lambda r: r[0].key)
    sources: list[Source] = []
    fingerprints: list[tuple[set[str], str]] = []
    for candidate, page, found in records:
        texts = {re.sub(r"\W+", " ", text.lower()).strip() for text, _, _, _ in found}
        twin = next((url for seen, url in fingerprints if len(texts & seen) >= max(1, 0.6 * len(texts))), None)
        if twin:
            failed.append({"url": candidate.url, "tier": "duplicate", "kind": candidate.kind, "reason": f"identical passages to {twin}; not listed twice"})
            continue
        fingerprints.append((texts, candidate.url))
        if len(sources) >= MAX_SOURCES:
            failed.append({
                "url": candidate.url, "tier": str(candidate.tier), "kind": candidate.kind,
                "reason": f"opened and relevant, but not used: the limit of {MAX_SOURCES} sources was reached",
            })
            continue
        source = Source(
            id=f"S{len(sources) + 1}", url=candidate.url, title=page.title or candidate.title,
            tier=candidate.tier, kind=candidate.kind, published_at=page.published_at,
            retrieved_at=page.fetched_at, publisher=publisher_name(candidate.url, candidate.kind, company),
            date_source=page.date_source,
            document_pages=(
                f"pages 1-{page.pages_read} of {page.pages_total} read"
                if page.pages_total and page.pages_read and page.pages_read < page.pages_total else ""
            ),
        )
        source.passages = [
            Passage(f"{source.id}.{n}", text, explanatory, matched, number)
            for n, (text, explanatory, matched, number) in enumerate(found, 1)
        ]
        sources.append(source)
    return sources


def _inspect_page(
    candidate: _Candidate, page: Page, *, company: str, topic: str, causes: Sequence[str], warnings: list[str]
) -> tuple[list | None, str | None]:
    """Check relevance of one opened page and extract passages; returns ``(passages, reject_reason)``."""
    if len(page.text.strip()) < 40 and not page.pages_total:
        return None, (
            "fetched, but the page has almost no readable text (it is rendered by scripts, so its content could not be read)"
            + (" - its report links were followed" if page.links else "")
        )
    if not names_company(page.text, company):
        return None, (
            "fetched, but the page does not mention the company"
            + (" (its report links were followed)" if page.links else "")
        )
    if page.pages_total and page.pages_read and page.pages_read < page.pages_total:
        warnings.append(f"{candidate.url}: only {page.pages_read} of {page.pages_total} pages could be read; later pages were not searched.")
    found = select_passages_paged(page.text, topic, causes)
    if not found:
        reason = (
            "fetched, but the page has almost no readable text (it may be rendered by scripts)"
            if len(page.text) < 500
            else "fetched, but no passage was relevant to the topic"
        )
        return None, reason + (" (an index page: its report links were followed)" if page.links else "")
    return found, None


def reuse_corpus_evidence(
    corpus: Sequence[tuple[_Candidate, Page]],
    *,
    company: str,
    topic: str,
    causes: Sequence[str],
    require_official: bool = False,
) -> Evidence | None:
    """Run passage selection over already-fetched pages for a company & period."""
    if not corpus:
        return None
    records: list[tuple[_Candidate, Page, list]] = []
    failed: list[dict[str, str]] = []
    warnings: list[str] = []
    inspected = 0
    for candidate, page in corpus:
        if (len(page.text.strip()) < 40 and not page.pages_total) or not names_company(page.text, company):
            continue
        inspected += 1
        found, _ = _inspect_page(candidate, page, company=company, topic=topic, causes=causes, warnings=warnings)
        if found:
            records.append((candidate, page, found))
    if not records:
        return None
    sources = _build_sources_from_records(records, company=company, failed=failed)
    assessment = assess_evidence(sources, causes, topic)
    if require_official and (not assessment["official_source_retrieved"] or assessment["strength"] != "supported"):
        return None
    return Evidence(
        topic=topic, sources=sources, queries=[], failed=failed, searches_failed=[],
        warnings=warnings, reused_from_cache=True,
        stats=_empty_stats(docs_reused=len(corpus), docs_inspected=inspected, topic_cache_hit=True),
    )


def gather_evidence(
    client: ResearchClient,
    *,
    company: str,
    domain: str | None,
    topic: str,
    causes: Sequence[str],
    period: str,
    cache: ResearchCache | None = None,
    ticker: str = "",
    task_budget_seconds: float | None = None,
    search_budget_seconds: float | None = None,
) -> Evidence:
    """Search, fetch top candidates, follow official index links, and extract passages within budgets."""
    period_key = normalize_period(period)
    task_budget = TASK_BUDGET_SECONDS if task_budget_seconds is None else max(0.1, float(task_budget_seconds))
    search_budget = min(task_budget * 0.55, float(SEARCH_BUDGET_SECONDS if search_budget_seconds is None else search_budget_seconds))
    started_mono = time.monotonic()
    task_deadline = started_mono + task_budget
    search_deadline = min(task_deadline, started_mono + search_budget)

    stats = _empty_stats()
    stats_lock = threading.Lock()
    is_web_client = isinstance(client, WebClient)

    def _record_failure(reason: str) -> None:
        if len(stats["failure_reasons"]) < 12:
            stats["failure_reasons"].append(reason[:60])

    def _run_search(query: str) -> list[SearchHit] | None:
        def execute() -> list[SearchHit] | None:
            retry_box = [0]
            try:
                hits = (
                    client.search(query, deadline=search_deadline, retry_counter=retry_box)
                    if is_web_client else client.search(query)
                )
            except ResearchError as error:
                stats["search_retries"] += retry_box[0]
                searches_failed.append(str(error))
                _record_failure(f"search:{type(error).__name__}")
                return None
            stats["search_retries"] += retry_box[0]
            return hits

        if cache is None:
            return execute()
        hit_cached, cached_hits, q_lock = cache.get_query_hits(query)
        if hit_cached and cached_hits is not None:
            stats["search_cache_hits"] += 1
            return cached_hits
        with q_lock:
            hit_cached, cached_hits, _ = cache.get_query_hits(query)
            if hit_cached and cached_hits is not None:
                stats["search_cache_hits"] += 1
                return cached_hits
            hits = execute()
            if hits is not None:
                cache.put_query_hits(query, hits)
            return hits

    queries = build_queries(company, domain, topic, period, causes)
    candidates: dict[str, _Candidate] = {}
    searches_failed: list[str] = []
    warnings: list[str] = []
    timed_out = False
    queries_executed: list[str] = []

    search_t0 = time.perf_counter()
    for order, query in enumerate(queries):
        if time.monotonic() > search_deadline:
            searches_failed.append(f"Search time budget ({search_budget:.0f} s) reached after {order} of {len(queries)} queries.")
            if time.monotonic() > task_deadline:
                timed_out = True
            break
        queries_executed.append(query)
        stats["search_queries"] += 1
        results = _run_search(query)
        if results is None:
            continue
        stats["search_results"] += len(results)
        for hit in results:
            norm_url, reject_reason = validate_and_normalize_url(hit.url)
            if norm_url is None:
                stats["urls_rejected"] += 1
                if reject_reason:
                    _record_failure(reject_reason)
                continue
            if norm_url not in candidates:
                tier, kind = classify_source(norm_url, hit.title, domain)
                candidates[norm_url] = _Candidate(
                    norm_url, hit.title, tier, kind, order, period_relevance(norm_url, hit.title, period), "search"
                )
        if _enough_official(candidates, order + 1):
            break
    stats["search_s"] = round(time.perf_counter() - search_t0, 4)

    ranked = sorted(candidates.values(), key=lambda c: c.key)
    if sec_user_agent("www.sec.gov") is None:
        ranked = [c for c in ranked if not _is_sec_host(urlparse(c.url).hostname)] + [c for c in ranked if _is_sec_host(urlparse(c.url).hostname)]
    attempt, overflow = ranked[:MAX_FETCH_ATTEMPTS], ranked[MAX_FETCH_ATTEMPTS:]
    not_attempted: list[dict[str, str]] = [
        {"url": c.url, "tier": str(c.tier), "kind": c.kind, "reason": "found by search but not opened: fetch limit reached"}
        for c in overflow if c.tier <= 2
    ]

    def _fetch_uncached(candidate: _Candidate) -> tuple[_Candidate, Page | None, str | None]:
        if time.monotonic() >= task_deadline:
            return candidate, None, "research task time budget reached before fetching"
        retry_box = [0]
        try:
            page = (
                client.fetch(candidate.url, deadline=task_deadline, retry_counter=retry_box)
                if is_web_client else client.fetch(candidate.url)
            )
        except Exception as error:
            permanent = isinstance(error, PermanentResearchError) or not isinstance(error, ResearchError)
            msg = str(error) if isinstance(error, ResearchError) else f"Could not fetch {candidate.url}: {type(error).__name__}: {error}"
            with stats_lock:
                stats["docs_fetched"] += 1
                stats["docs_rejected"] += 1
                stats["fetch_retries"] += retry_box[0]
                _record_failure(f"{'perm' if permanent else 'err'}:{msg}")
            if cache is not None and permanent:
                cache.put_page_entry(candidate.url, _CachedPageEntry(None, msg, permanent=True))
            return candidate, None, msg

        with stats_lock:
            stats["docs_fetched"] += 1
            stats["fetch_retries"] += retry_box[0]
        if cache is not None:
            cache.put_page_entry(candidate.url, _CachedPageEntry(page, None, permanent=False))
            cache.add_to_corpus(ticker, period_key, candidate, page)
        return candidate, page, None

    def fetch_candidate(candidate: _Candidate) -> tuple[_Candidate, Page | None, str | None]:
        if cache is None:
            return _fetch_uncached(candidate)
        cached_entry, url_lock = cache.get_page_entry(candidate.url)
        if cached_entry is not None:
            with stats_lock:
                stats["docs_reused"] += 1
            return candidate, cached_entry.page, cached_entry.error
        with url_lock:
            cached_entry, _ = cache.get_page_entry(candidate.url)
            if cached_entry is not None:
                with stats_lock:
                    stats["docs_reused"] += 1
                return candidate, cached_entry.page, cached_entry.error
            return _fetch_uncached(candidate)

    def run_fetch_batch(batch: list[_Candidate]) -> list[tuple[_Candidate, Page | None, str | None]]:
        nonlocal timed_out
        if not batch:
            return []
        remaining = task_deadline - time.monotonic()
        if remaining <= 0.05:
            timed_out = True
            for c in batch:
                if c.tier <= 2:
                    not_attempted.append({"url": c.url, "tier": str(c.tier), "kind": c.kind, "reason": "research task time budget reached before fetching"})
            return []
        pool = ThreadPoolExecutor(max_workers=min(4, len(batch)))
        future_map = {pool.submit(fetch_candidate, c): c for c in batch}
        done, not_done = wait(future_map.keys(), timeout=remaining)
        results: list[tuple[_Candidate, Page | None, str | None]] = []
        for fut, cand in future_map.items():
            if fut in done:
                try:
                    results.append(fut.result())
                except Exception as error:
                    results.append((cand, None, f"{type(error).__name__}: {error}"))
        if not_done:
            timed_out = True
            for fut in not_done:
                fut.cancel()
                cand = future_map[fut]
                if cand.tier <= 2:
                    not_attempted.append({"url": cand.url, "tier": str(cand.tier), "kind": cand.kind, "reason": "research task time budget reached before fetch completed"})
                with stats_lock:
                    stats["docs_rejected"] += 1
                    _record_failure(f"timeout:{cand.url}")
            pool.shutdown(wait=False, cancel_futures=True)
        else:
            pool.shutdown(wait=True)
        return results

    records: list[tuple[_Candidate, Page, list]] = []
    failed: list[dict[str, str]] = []
    opened: list[Page] = []

    def inspect_batch(batch_results: list[tuple[_Candidate, Page | None, str | None]]) -> None:
        for candidate, page, error in batch_results:
            problem = {"url": candidate.url, "tier": str(candidate.tier), "kind": candidate.kind}
            if page is None:
                failed.append({**problem, "reason": error or "unknown"})
                continue
            if candidate.tier <= 2 and page.links:
                opened.append(page)
            found, reject_reason = _inspect_page(
                candidate, page, company=company, topic=topic, causes=causes, warnings=warnings
            )
            if reject_reason is not None:
                failed.append({**problem, "reason": reject_reason})
                if "no passage was relevant" not in reject_reason:
                    stats["docs_rejected"] += 1
                else:
                    stats["docs_inspected"] += 1
                continue
            stats["docs_inspected"] += 1
            assert found is not None
            records.append((candidate, page, found))

    inspect_batch(run_fetch_batch(attempt))
    followed: list[_Candidate] = []
    if opened and (task_deadline - time.monotonic()) >= 3.0:
        followed = _links_to_follow(opened, domain, period, set(candidates))
        if followed:
            inspect_batch(run_fetch_batch(followed))
            for candidate in followed:
                candidates[candidate.url] = candidate

    sources = _build_sources_from_records(records, company=company, failed=failed)
    if timed_out:
        warnings.append(
            f"Research task reached its {task_budget:.0f}s time budget; results are partial and uninspected claims remain UNVERIFIED HYPOTHESIS (not disproven)."
        )
    return Evidence(
        topic=topic, sources=sources, queries=queries_executed or queries, failed=failed,
        searches_failed=searches_failed, not_attempted=not_attempted,
        followed_links=[c.url for c in followed], warnings=warnings,
        timed_out=timed_out, partial=timed_out, stats=stats,
    )


def supporting_sources(evidence: Evidence, causes: Sequence[str]) -> list[dict[str, object]]:
    """Sources that mention a candidate cause or official sources with explanatory passages."""
    result = []
    for source in evidence.sources:
        useful = [p for p in source.passages if p.matched_causes or (source.tier <= 2 and p.explanatory)]
        if not useful:
            continue
        best = max(useful, key=lambda p: (bool(p.matched_causes) and p.explanatory, len(p.matched_causes), p.explanatory))
        result.append({
            "url": source.url,
            "citation": source.citation,
            "tier": source.tier,
            "excerpt": best.text[:300].rstrip() + ("..." if len(best.text) > 300 else ""),
            "page": best.page,
            "pages": sorted({p.page for p in useful if p.page}),
            "causes_mentioned": sorted({c for p in useful for c in p.matched_causes}),
        })
    return sorted(result, key=lambda r: r["tier"])


def inspection_problems(evidence: Evidence) -> list[dict[str, str]]:
    """Official sources that genuinely failed or were only partly inspected, each with the reason."""
    has_official = any(s.tier <= 2 for s in evidence.sources)
    problems = [
        {"url": f["url"], "reason": f["reason"]}
        for f in evidence.failed
        if f.get("tier", "3") in ("1", "2")
        and "report links were followed" not in f["reason"]
        and "sources was reached" not in f["reason"]
    ]
    problems += [
        {"url": n["url"], "reason": n["reason"]}
        for n in evidence.not_attempted
        if not has_official or "fetch limit reached" not in n["reason"]
    ]
    problems += [
        {"url": w.split(": ", 1)[0], "reason": w.split(": ", 1)[1]}
        for w in evidence.warnings
        if ": " in w and w.startswith(("http://", "https://"))
    ]
    return problems


def serialize_evidence(evidence: Evidence, causes: Sequence[str]) -> dict[str, object]:
    official_failed = [f for f in evidence.failed if f.get("tier", "3") in ("1", "2")]
    other_failed = [f for f in evidence.failed if f.get("tier", "3") not in ("1", "2")][:5]
    payload: dict[str, object] = {
        "sources": [
            {
                "source_id": s.id,
                "title": s.title,
                "publisher": s.publisher or (urlparse(s.url).hostname or ""),
                "url": s.url,
                "source_tier": s.tier,
                "source_kind": s.kind,
                "published_at": s.published_at.isoformat() if s.published_at else None,
                "published_at_source": s.date_source or None,
                "retrieved_at": s.retrieved_at.isoformat(),
                "inspected": True,
                "document_pages_read": s.document_pages or "whole document",
                "citation": s.citation,
                "passages": [
                    {"passage_id": p.id, "page": p.page, "text": p.text, "explanatory_language": p.explanatory, "matches_causes": p.matched_causes}
                    for p in s.passages
                ],
            }
            for s in evidence.sources
        ],
        "evidence_assessment": assess_evidence(evidence.sources, causes, evidence.topic),
        "searches": evidence.queries,
        "search_failures": evidence.searches_failed,
        "unusable_sources": official_failed + other_failed,
        "official_sources_not_inspected": inspection_problems(evidence),
        "report_links_followed_from_index_pages": evidence.followed_links,
    }
    if evidence.timed_out:
        payload["timed_out"] = True
        payload["partial_research"] = True
    if evidence.reused_from_cache:
        payload["reused_from_cache"] = True
    if evidence.warnings:
        payload["warnings"] = list(evidence.warnings)
    return payload
