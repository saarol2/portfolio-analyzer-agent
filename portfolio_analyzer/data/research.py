"""Web research: find sources, fetch them and pull out the relevant passages.

This module only retrieves and ranks evidence; it never calculates financial
figures. Every source it returns was actually fetched, so a citation can always
be traced to real text. Sources are tiered:

1. official filings and reports (SEC filings; annual/interim reports and filings
   on the company's own domain)
2. official earnings releases, company IR pages, release wires and the company's own
   earnings-call transcripts
3. financial news and independent analysis

Whether a candidate cause is *mentioned* in the retrieved text is checked
deterministically (``assess_evidence``). Mentioned is not the same as
confirmed: the analyst must still read the passage.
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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from typing import Any, Protocol, Sequence
from urllib.parse import quote, urljoin, urlparse, urlsplit, urlunsplit

logging.getLogger("pypdf").setLevel(logging.CRITICAL)  # damaged PDFs would otherwise spam the terminal

USER_AGENT = "Mozilla/5.0 (compatible; portfolio-analyzer-course-project)"
MAX_DOWNLOAD_BYTES = 35_000_000
MAX_PDF_PAGES = 300  # long annual reports keep financial statements and notes toward the back
PDF_TIME_BUDGET_SECONDS = 18  # per-PDF extraction cap (also bounded by remaining task deadline)
MAX_SOURCES = 4
MAX_FETCH_ATTEMPTS = 6
MAX_LINKS_FOLLOWED = 2
SEARCH_BUDGET_SECONDS = 20  # bounded query loop so time remains for fetching & PDF parsing
TASK_BUDGET_SECONDS = 50  # overall cap per research task
MAX_TOPICS_PER_COMPANY_TURN = 3
MAX_CUMULATIVE_RESEARCH_SECONDS = 110.0
PASSAGES_PER_SOURCE = 3
PASSAGE_CHARS = 800

# What the answer calls the strongest label a causal claim can carry.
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
    """A document that was actually opened. PDF text separates pages with a form feed (``\\f``)."""

    url: str
    title: str
    text: str
    published_at: date | None
    fetched_at: datetime
    links: tuple[tuple[str, str], ...] = ()  # (absolute url, anchor text) of an HTML page
    pages_read: int | None = None  # PDFs: pages whose text was extracted ...
    pages_total: int | None = None  # ... out of the pages the document has
    date_source: str = ""  # where published_at came from ("page metadata", "PDF metadata"), if known


class ResearchClient(Protocol):
    def search(self, query: str, max_results: int = 5) -> list[SearchHit]: ...

    def fetch(self, url: str) -> Page: ...


@dataclass
class Passage:
    id: str
    text: str
    explanatory: bool
    matched_causes: list[str]
    page: int | None = None  # PDF page number (1-based) the passage starts on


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
    document_pages: str = ""  # e.g. "pages 1-450 of 520 read"; empty when the whole document was read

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
    not_attempted: list[dict[str, str]] = field(default_factory=list)  # official candidates beyond the fetch limit
    followed_links: list[str] = field(default_factory=list)  # report links taken from official index pages
    warnings: list[str] = field(default_factory=list)
    timed_out: bool = False
    partial: bool = False
    reused_from_cache: bool = False
    stats: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# text extraction


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "form", "iframe"}
    _BLOCK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table", "td", "th"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self.published: str | None = None
        self.links: list[tuple[str, str]] = []  # (href, anchor text), also from navigation lists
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
            if key in {"article:published_time", "og:article:published_time", "datepublished", "date", "pubdate", "dc.date", "dc.date.issued"}:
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
    """(title, visible text, publication date if the page states one, absolute links)."""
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
    """Return (title, visible text, publication date if the page states one)."""
    title, text, published, _ = extract_page(markup)
    return title, text, published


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
    host = (host or "").lower()
    return host == "sec.gov" or host.endswith(".sec.gov")


def sec_user_agent(host: str | None) -> str | None:
    """The SEC only serves clients that declare who they are (its fair-access policy). The declaration
    comes from the SEC_USER_AGENT environment variable and is sent to SEC hosts only."""
    return (os.environ.get("SEC_USER_AGENT") or "").strip() or None if _is_sec_host(host) else None


_BINARY_EXTENSIONS = (
    ".zip", ".tar", ".gz", ".rar", ".7z", ".xls", ".xlsx", ".csv",
    ".doc", ".docx", ".ppt", ".pptx", ".png", ".jpg", ".jpeg", ".gif",
    ".webp", ".svg", ".ico", ".mp3", ".mp4", ".mov", ".avi", ".webm",
    ".exe", ".dmg", ".woff", ".woff2", ".ttf", ".css", ".js",
)
_PERMANENT_HTTP_CODES = frozenset({400, 401, 403, 404, 405, 410, 414, 451})
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def validate_and_normalize_url(url: str) -> tuple[str | None, str | None]:
    """Validate and safely percent-encode a URL before fetching.

    Returns ``(normalized_url, None)`` or ``(None, reason)``. Prevents
    ``http.client.InvalidURL`` crashes from spaces/Unicode/control characters
    and rejects non-document extensions or search-engine redirects early.
    """
    if not isinstance(url, str):
        return None, "invalid URL: not a string"
    raw = url.strip()
    if not raw:
        return None, "invalid URL: empty"
    if _CONTROL_CHARS.search(raw):
        return None, f"invalid URL (contains control characters): {raw[:120]}"
    try:
        parts = urlsplit(raw)
        port = parts.port  # raises ValueError on invalid port like :abc or :99999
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


class WebClient:
    """Keyless web search (DuckDuckGo via ``ddgs``) and polite page fetching."""

    def __init__(self, timeout: int = 12, *, search_timeout: int = 8) -> None:
        self._timeout = timeout
        self._search_timeout = search_timeout
        self._search_sem = threading.Semaphore(2)  # polite concurrency without global serialization

    def search(
        self,
        query: str,
        max_results: int = 5,
        *,
        deadline: float | None = None,
        retry_counter: list[int] | None = None,
    ) -> list[SearchHit]:
        try:
            from ddgs import DDGS
        except ImportError as error:  # a missing optional dependency must read as a failed search, not crash the tool
            raise PermanentResearchError(
                f"Web search is unavailable: the 'ddgs' package is not installed ({error})"
            ) from None

        last_error: Exception | None = None
        for attempt in range(2):  # at most 1 bounded retry for transient search errors
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.5:
                    raise TransientResearchError(
                        f"Search budget expired before query {query!r}"
                    )
                req_timeout = max(2, min(self._search_timeout, int(remaining)))
            else:
                req_timeout = self._search_timeout
            if attempt > 0:
                if retry_counter is not None:
                    retry_counter[0] += 1
                time.sleep(min(0.4, max(0.0, (deadline - time.monotonic()) / 4)) if deadline else 0.4)
            try:
                with self._search_sem:
                    results = DDGS(timeout=req_timeout).text(query, max_results=max_results)
            except (ValueError, TypeError) as error:
                raise PermanentResearchError(
                    f"Search failed for {query!r}: {type(error).__name__}: {error}"
                ) from None
            except Exception as error:  # ddgs raises its own transient error types
                last_error = error
                continue
            hits: list[SearchHit] = []
            for r in results or ():
                href = str(r.get("href", ""))
                if not href.startswith(("http://", "https://")) or is_search_redirect(href):
                    continue
                hits.append(SearchHit(r.get("title", ""), href, r.get("body", "")))
            return hits
        raise TransientResearchError(
            f"Search failed for {query!r}: {type(last_error).__name__}: {last_error}"
        )

    def fetch(
        self,
        url: str,
        *,
        deadline: float | None = None,
        retry_counter: list[int] | None = None,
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
        body: bytes | None = None
        content_type = ""
        last_transient: Exception | None = None
        for attempt in range(2):  # bounded 1 retry for genuine transient errors only
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.5:
                    raise TransientResearchError(f"Timed out before fetching {normalized}")
                req_timeout = min(float(self._timeout), max(1.0, remaining))
            else:
                req_timeout = float(self._timeout)
            if attempt > 0:
                if retry_counter is not None:
                    retry_counter[0] += 1
                time.sleep(0.35)
            try:
                with urllib.request.urlopen(request, timeout=req_timeout) as response:
                    content_type = response.headers.get("Content-Type", "").lower()
                    body = response.read(MAX_DOWNLOAD_BYTES + 1)
                break
            except urllib.error.HTTPError as error:
                hint = ""
                if error.code == 403 and _is_sec_host(parsed.hostname) and not os.environ.get("SEC_USER_AGENT"):
                    hint = (
                        " (SEC EDGAR refuses clients that do not identify themselves: set SEC_USER_AGENT in .env to "
                        "'Your Name your.email@example.com', as the SEC's fair-access policy requires)"
                    )
                msg = f"Could not fetch {normalized}: {type(error).__name__}: {error}{hint}"
                if error.code in _TRANSIENT_HTTP_CODES and attempt == 0 and (deadline is None or deadline - time.monotonic() > 2.0):
                    last_transient = error
                    continue
                if error.code in _PERMANENT_HTTP_CODES or error.code not in _TRANSIENT_HTTP_CODES:
                    raise PermanentResearchError(msg) from None
                raise TransientResearchError(msg) from None
            except (http.client.InvalidURL, UnicodeEncodeError, ValueError) as error:
                raise PermanentResearchError(
                    f"Invalid URL {normalized}: {type(error).__name__}: {error}"
                ) from None
            except (http.client.RemoteDisconnected, http.client.IncompleteRead, TimeoutError, ConnectionError) as error:
                last_transient = error
                if attempt == 0 and (deadline is None or deadline - time.monotonic() > 2.0):
                    continue
                raise TransientResearchError(
                    f"Could not fetch {normalized}: {type(error).__name__}: {error}"
                ) from None
            except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
                last_transient = error
                reason_str = str(getattr(error, "reason", error)).lower()
                is_dns_or_permanent = "getaddrinfo" in reason_str or "name or service not known" in reason_str
                if is_dns_or_permanent:
                    raise PermanentResearchError(
                        f"Could not fetch {normalized}: {type(error).__name__}: {error}"
                    ) from None
                if attempt == 0 and (deadline is None or deadline - time.monotonic() > 2.0):
                    continue
                raise TransientResearchError(
                    f"Could not fetch {normalized}: {type(error).__name__}: {error}"
                ) from None

        if body is None:
            raise TransientResearchError(
                f"Could not fetch {normalized}: {type(last_transient).__name__}: {last_transient}"
            )
        if len(body) > MAX_DOWNLOAD_BYTES:  # a truncated PDF cannot be parsed, so do not try
            raise PermanentResearchError(
                f"{normalized} is larger than the {MAX_DOWNLOAD_BYTES // 1_000_000} MB download limit"
            )
        now = datetime.now(timezone.utc)
        # Trust the file signature over the Content-Type: report PDFs are often served as octet-stream.
        if body[:5] == b"%PDF-" or "pdf" in content_type or normalized.lower().split("?")[0].endswith(".pdf"):
            text, title, published, read, total = _pdf_content(body, normalized, deadline=deadline)
            return Page(
                normalized, title, text, published, now,
                pages_read=read, pages_total=total,
                date_source="PDF metadata" if published else "",
            )
        if "html" in content_type or "text" in content_type or "xml" in content_type:
            title, text, published, links = extract_page(body.decode("utf-8", errors="replace"), normalized)
            return Page(
                normalized, title, text, published, now,
                links=tuple(links), date_source="page metadata" if published else "",
            )
        raise PermanentResearchError(f"Unsupported content type {content_type!r} at {normalized}")


_SEARCH_ENGINE_HOSTS = ("bing.com", "duckduckgo.com", "google.com", "googleadservices.com", "doubleclick.net", "googlesyndication.com", "yahoo.com")


def is_search_redirect(url: str) -> bool:
    """Search-engine result wrappers and advertisement redirects (e.g. ``bing.com/aclick``) are not
    sources: they are never the company's own page and would be 'fetched' as an unrelated advert."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    path = urlparse(url).path.lower()
    return any(host == h or host.endswith("." + h) for h in _SEARCH_ENGINE_HOSTS) and (
        path.startswith(("/aclick", "/ck/", "/y.js", "/url", "/aclk", "/search")) or host.endswith(("adservices.com", "doubleclick.net", "googlesyndication.com"))
    )


def _parse_pdf_date(value: object) -> date | None:
    match = re.match(r"D:(\d{4})(\d{2})(\d{2})", str(value or ""))
    return parse_date("-".join(match.groups())) if match else None


def _pdf_content(
    data: bytes, url: str, *, deadline: float | None = None
) -> tuple[str, str, date | None, int, int]:
    """(text with a form feed between pages, title, date, pages read, pages in the document).

    Reading stops at ``MAX_PDF_PAGES``, ``PDF_TIME_BUDGET_SECONDS``, or the task ``deadline``;
    the caller sees how far it got (pages read < pages total) and reports it instead of treating
    a partial read as the whole document."""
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
            except Exception:  # one unreadable page must not discard the document
                texts.append("")
        meta = reader.metadata
        title = str(getattr(meta, "title", "") or "").strip()
        published = _parse_pdf_date(getattr(meta, "creation_date_raw", None) or (meta or {}).get("/CreationDate"))
    except ResearchError:
        raise
    except Exception as error:  # pypdf raises many error types on malformed files
        raise PermanentResearchError(f"Could not read PDF {url}: {type(error).__name__}: {error}") from None
    if not "".join(texts).strip():
        raise PermanentResearchError(f"PDF {url} contains no extractable text (it may be scanned images)")
    return "\f".join(texts), title, published, len(texts), total


# --------------------------------------------------------------------------
# source tiers and passages

_WIRES = ("globenewswire.com", "businesswire.com", "prnewswire.com", "cision.com", "mfn.se", "q4cdn.com", "newsweb.oslobors.no")
_IR_HOSTING = ("q4cdn.com",)  # file hosting used by companies' own investor-relations sites
_REGULATORS = ("federalreserve.gov", "fdic.gov", "occ.gov", "ecb.europa.eu", "eba.europa.eu", "bis.org", "fi.se", "finanssivalvonta.fi")
_REPORT_WORDS = (
    "annual report", "annual and sustainability report", "10-k", "10k", "10-q", "10q", "20-f", "form 10", "interim report",
    "quarterly report", "half-year report", "half year report", "year-end report", "year end report", "financial statements",
    "arsredovisning", "årsredovisning", "bokslutskommuniké", "tilinpäätös",
)
_EARNINGS_WORDS = (
    "earnings release", "earnings results", "financial supplement", "quarterly results", "results", "press release", "presentation",
    "shareholder letter", "financial report", "earnings", "fourth quarter", "third quarter", "second quarter", "first quarter",
)
_TRANSCRIPT_WORDS = ("transcript", "earnings call")


_LEGAL = {"inc", "corp", "corporation", "company", "ltd", "limited", "plc", "group", "holding", "holdings", "publ", "the", "class", "ser"}


def names_company(text: str, company: str) -> bool:
    """Does the page mention the company at all? Guards against look-alike results (Etsy for Essity)."""
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", company) if len(w) >= 4 and w.lower() not in _LEGAL]
    lowered = text.lower()
    return not words or any(w in lowered for w in words)


def registered_domain(website: str | None) -> str | None:
    """'https://www.example.com/x' -> 'example.com'."""
    host = (urlparse(website or "").hostname or "").lower().removeprefix("www.")
    return host or None


def _normalize_label(text: str) -> str:
    """'Annual-Report-2025_print.pdf' -> 'annual report 2025 print pdf' so word lists match URLs too."""
    return re.sub(r"[\s\-_/+.%]+", " ", text.lower())


def classify_source(url: str, title: str, company_domain: str | None) -> tuple[int, str]:
    """Tier (1 best) and a plain-language kind for a source."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    label = _normalize_label(f"{title} {url}")
    on_company_site = bool(company_domain) and (host == company_domain or host.endswith("." + company_domain))
    if host == "sec.gov" or host.endswith(".sec.gov"):
        return 1, "SEC filing"
    if any(host == w or host.endswith("." + w) for w in _REGULATORS):
        return 1, "regulator publication"
    if on_company_site:
        if any(_normalize_label(w) in label for w in _REPORT_WORDS):
            return 1, "company annual/interim report"
        if any(_normalize_label(w) in label for w in _TRANSCRIPT_WORDS):
            return 2, "company earnings call material"
        if any(_normalize_label(w) in label for w in ("earnings release", "earnings supplement", "earnings press release", "earnings presentation", "financial supplement", "quarterly results")):
            return 2, "company earnings release"
        return 2, "company investor material"
    if any(host == w or host.endswith("." + w) for w in _IR_HOSTING):
        # a file on the company's own IR platform is the company's document; the page must still name the company
        if any(_normalize_label(w) in label for w in _REPORT_WORDS):
            return 1, "company annual/interim report (hosted on an investor-relations platform)"
        if any(_normalize_label(w) in label for w in _TRANSCRIPT_WORDS):
            return 2, "company earnings call transcript (hosted on an investor-relations platform)"
        return 2, "company earnings release or investor material (hosted on an investor-relations platform)"
    if any(host == w or host.endswith("." + w) for w in _WIRES):
        # q4cdn.com, cision.com etc. host companies' own investor-relations files: an annual/interim report or
        # 10-K served from there is the company's document (the page must still name the company to be used).
        if any(_normalize_label(w) in label for w in _REPORT_WORDS):
            return 1, "company annual/interim report (hosted on an investor-relations platform)"
        return 2, "company release (distribution service)"
    if any(w in label for w in _TRANSCRIPT_WORDS):
        # a third party's transcript or "highlights" article is secondary: only the company's own copy is official
        return 3, "earnings call transcript or summary (third party)"
    return 3, "news or analysis"


def publisher_name(url: str, kind: str, company: str) -> str:
    """Who published the document: the company or regulator for official sources, else the website."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    if host == "sec.gov" or host.endswith(".sec.gov"):
        return "U.S. Securities and Exchange Commission"
    if host == "federalreserve.gov" or host.endswith(".federalreserve.gov"):
        return "Board of Governors of the Federal Reserve System"
    if kind.startswith("company") and "distribution" not in kind:
        return company  # also for reports hosted on the company's investor-relations platform
    return host


def period_relevance(url: str, title: str, period: str) -> int:
    """How well a document's name fits the period asked for (higher is better): the right year, and an
    annual report for a full-year question or interim/earnings material for a quarter."""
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


def connects(passage: str, cause: str, topic: str = "") -> bool:
    """Does the passage itself tie ``cause`` to the change being explained?

    One sentence must name the cause AND use an explicit causal connector ("due to", "driven by",
    "as a result of"...) AND not be hedged or forward-looking (uncertainty, may, expected, outlook).
    The passage must also discuss the topic. Merely mentioning a cause, a strategy, a risk factor or
    an accounting-policy note does not pass.
    """
    topic_words = {w for w in _tokens(topic) if len(w) > 3}
    if topic_words and not topic_words & _tokens(passage):
        return False
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage):
        if mentions(sentence, cause) and _CAUSAL.search(sentence) and not _HEDGED.search(sentence):
            return True
    return False


def _stem(word: str) -> str:
    word = word.lower()
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def _tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text)}


def mentions(text: str, phrase: str) -> bool:
    """True if every meaningful word of ``phrase`` appears in ``text``."""
    wanted = _tokens(phrase)
    return bool(wanted) and wanted <= _tokens(text)


def _narrative(window: str) -> bool:
    """Prose rather than a table row: many words, few digits."""
    words = re.findall(r"[A-Za-z]{3,}", window)
    digits = sum(c.isdigit() for c in window)
    return len(words) >= 12 and digits / max(len(window), 1) < 0.12


def _sentences(text: str) -> list[tuple[int | None, str]]:
    paged = "\f" in text  # PDF text keeps page boundaries
    return [
        (number if paged else None, sentence.strip())
        for number, chunk in enumerate(text.split("\f"), 1)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", chunk)
        if len(sentence.strip()) > 25
    ]


def select_passages_paged(
    text: str, topic: str, causes: Sequence[str], limit: int = PASSAGES_PER_SOURCE
) -> list[tuple[str, bool, list[str], int | None]]:
    """Passages (text, explanatory?, matched causes, PDF page) most relevant to the topic and causes.

    Passages are verbatim windows of text. Each candidate cause gets its best passage and its best
    *narrative* passage (an explanation in prose, not just a table row) before the remaining slots go
    to the best-scoring windows, so a statement of figures cannot crowd out the note that explains
    them. At most ``min(max(limit, 2 * len(causes)), 8)`` passages."""
    items = _sentences(text)
    sentence_tokens = [_tokens(sentence) for _, sentence in items]
    cause_tokens = {c: _tokens(c) for c in causes}
    topic_words = {w for w in _tokens(topic) if len(w) > 3}
    relevant = topic_words.union(*cause_tokens.values())
    scored: list[tuple[int, int, str, bool, list[str], bool, int | None]] = []
    for index in range(len(items)):
        if not sentence_tokens[index] & relevant:
            continue  # a passage starts at a relevant sentence, so its page number is the page of that sentence
        # one sentence of context before it (same page only), two after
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

    for cause in causes:  # coverage first: the best passage for each candidate cause
        if not any(cause in matched for _, _, matched, _ in chosen):
            next((e for e in ranked if cause in e[4] and take(e)), None)
    for cause in causes:  # then the best explanation in prose for each of them
        next((e for e in ranked if cause in e[4] and e[5] and take(e)), None)
    for entry in ranked:
        if len(chosen) >= limit:
            break
        take(entry)
    return chosen


def select_passages(text: str, topic: str, causes: Sequence[str], limit: int = PASSAGES_PER_SOURCE) -> list[tuple[str, bool, list[str]]]:
    """``select_passages_paged`` without the page numbers."""
    return [(window, explanatory, matched) for window, explanatory, matched, _ in select_passages_paged(text, topic, causes, limit)]


def assess_evidence(sources: Sequence[Source], causes: Sequence[str], topic: str = "") -> dict[str, object]:
    """How well the retrieved sources support an explanation.

    ``strength``: "none" (no relevant passages), "limited" (only news/analysis or
    passages that do not explain) or "supported" (an official source with an
    explanatory passage). ``cause_support`` says, per candidate cause, whether
    the retrieved text mentions it; mentioned is not proof of causation.
    """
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
        support[cause] = {
            # A fact or figure (not a cause): is it stated, with a number, in an inspected official document?
            "fact_support": (
                "stated_in_official_source" if stated else "mentioned_in_official_source_without_figures" if official_hits
                else "mentioned_in_news_or_analysis_only" if hits else "not_found"
            ),
            "official_passage_ids": [p.id for _, p in official_hits],
            "status": "mentioned_in_sources" if hits else "not_found_in_retrieved_sources",
            "passage_ids": [p.id for _, p in hits],
            "best_source_tier": min((s.tier for s, _ in hits), default=None),
            # The strongest label the evidence can bear; the agent may go lower, never higher.
            "max_supported_label": (
                "confirmed" if any(s.tier <= 2 and connects(p.text, cause, topic) for s, p in hits)
                else "plausible" if hits else "unconfirmed"
            ),
        }
        support[cause]["evidence_label"] = EVIDENCE_LABELS[support[cause]["max_supported_label"]]
    official = sorted({s.url for s, _ in passages if s.tier <= 2})
    return {
        "strength": strength,
        "official_source_retrieved": bool(official),
        "official_source_urls": official,
        "source_mix": {TIER_LABELS[t]: len({s.url for s, _ in passages if s.tier == t}) for t in (1, 2, 3)},
        "cause_support": support,
    }


# --------------------------------------------------------------------------
# orchestration


_CAPITAL_WORDS = ("cet1", "capital ratio", "regulatory capital", "tier 1", "capital requirement", "capital buffer")
MAX_QUERIES = 8


def is_capital_topic(topic: str, causes: Sequence[str] = ()) -> bool:
    text = f"{topic} {' '.join(causes)}".lower()
    return any(w in text for w in _CAPITAL_WORDS)


def _short(topic: str, words: int = 8) -> str:
    return " ".join(topic.split()[:words])


def build_queries(company: str, domain: str | None, topic: str, period: str, causes: Sequence[str] = ()) -> list[str]:
    """Search queries, official sources (filings, annual/interim reports, earnings releases,
    regulators) first and news last. Queries are short, plain and deduplicated."""
    short = _short(topic)
    year = re.search(r"\b(20\d\d)\b", period)
    quarterly = bool(re.search(r"\bq[1-4]\b|quarter", period.lower())) and "full year" not in period.lower()
    raw_queries: list[str] = []
    if is_capital_topic(topic, causes):
        if domain:
            raw_queries.append(f"{company} {period} earnings release common equity Tier 1 capital ratio site:{domain}")
            raw_queries.append(f"{company} {period} financial supplement CET1 capital ratio site:{domain}")
            raw_queries.append(f"{company} {period} form 10-Q quarterly report regulatory capital site:{domain}")
        raw_queries += [
            f"{company} {period} 10-Q regulatory capital CET1 stress capital buffer G-SIB surcharge site:sec.gov",
            f"{company} {period} earnings release CET1 capital ratio standardized",
            f"{company} stress capital buffer requirement site:federalreserve.gov",
            f"{company} stress capital buffer requirement Federal Reserve",
            f"{company} G-SIB surcharge capital conservation buffer CET1 requirement {period}",
        ]
    else:
        if domain:
            raw_queries.append(f"{company} {short} {period} site:{domain}")
            raw_queries.append(
                f"{company} {period} earnings release site:{domain}" if quarterly
                else f"{company} annual report {year.group(1) if year else period} site:{domain}"
            )
        raw_queries += [
            f"{company} {'quarterly report 10-Q' if quarterly else 'annual report 10-K'} {period}",
            f"{company} {period} earnings release {short}",
            f"{company} {short} {period} site:sec.gov",
            f"{company} {period} earnings call transcript {short}",
            f"{company} {short} {period}",  # general (news) search last
        ]
    seen: set[str] = set()
    queries: list[str] = []
    for q in raw_queries:
        cleaned = " ".join(q.split())
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            queries.append(cleaned)
    return queries[:MAX_QUERIES]


# --------------------------------------------------------------------------
# topic / period normalization, overlap detection and thread-safe reuse cache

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

_PHRASE_SYNONYMS: tuple[tuple[str, str], ...] = (
    (r"\bcapital\s+expenditures?\b", "capex"),
    (r"\bfree\s+cash\s+flows?\b", "fcf"),
    (r"\boperating\s+cash\s+flows?\b", "ocf"),
    (r"\bnet\s+income\b", "net_income"),
    (r"\boperating\s+income\b", "operating_income"),
    (r"\boperating\s+margins?\b", "operating_margin"),
    (r"\bnet\s+margins?\b", "net_margin"),
    (r"\bcommon\s+equity\s+tier\s*1\b", "cet1"),
    (r"\btier\s*1\b", "cet1"),
    (r"\btrainium\s*3\b", "trainium3"),
    (r"\bdata\s+cent(?:er|re)s?\b", "datacenter"),
    (r"\bai\s+infrastructure\b", "ai_infra"),
    (r"\bnon[\s\-]controlling\s+interests?\b", "nci"),
    (r"\bdiscontinued\s+operations?\b", "discontinued_ops"),
    (r"\bshare\s+buybacks?\b", "buyback"),
)


def normalize_period(period: str) -> str:
    """Canonical key for a reporting period so FY 2025 / full year 2025 match, while Q3 2026 stays distinct."""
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
        q_map = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
        return f"q{q_map[word_q.group(1)]}:{word_q.group(2)}"
    fy_match = re.search(r"\b(20\d\d)\b", text)
    if fy_match and ("full" in text or "fiscal" in text or "fy" in text or "annual" in text or text == fy_match.group(1)):
        return f"fy:{fy_match.group(1)}"
    return text


def normalize_topic_tokens(topic: str, causes: Sequence[str] = ()) -> frozenset[str]:
    """Canonical concept tokens for topic/cause overlap detection."""
    text = f"{topic} {' '.join(causes)}".lower()
    for pattern, replacement in _PHRASE_SYNONYMS:
        text = re.sub(pattern, f" {replacement} ", text)
    raw = re.findall(r"[a-z0-9_]+", text)
    tokens: set[str] = set()
    for word in raw:
        if len(word) < 2:
            continue
        stemmed = word[:-1] if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is", "aws", "eps", "ops")) else word
        if stemmed not in _TOPIC_STOPWORDS and word not in _TOPIC_STOPWORDS:
            tokens.add(stemmed)
    return frozenset(tokens)


def topics_overlap(
    topic_a: str, causes_a: Sequence[str], topic_b: str, causes_b: Sequence[str]
) -> bool:
    """True when two research requests for the SAME company & period investigate essentially the same topic."""
    core_a = normalize_topic_tokens(topic_a)
    core_b = normalize_topic_tokens(topic_b)
    if core_a and core_b:
        if core_a == core_b:
            return True
        inter = len(core_a & core_b)
        union = len(core_a | core_b)
        if union and inter / union >= 0.60:
            return True
        # Subset check when the smaller topic is specific enough (e.g. "capex" vs "capex & fcf")
        smaller, larger = (core_a, core_b) if len(core_a) <= len(core_b) else (core_b, core_a)
        if smaller <= larger and (len(smaller) >= 2 or (len(smaller) == 1 and smaller & {"capex", "fcf", "ocf", "trainium3"})):
            return True
    full_a = normalize_topic_tokens(topic_a, causes_a)
    full_b = normalize_topic_tokens(topic_b, causes_b)
    if full_a and full_b:
        inter = len(full_a & full_b)
        union = len(full_a | full_b)
        if union and inter / union >= 0.65:
            return True
    return False


@dataclass
class _Candidate:
    url: str
    title: str
    tier: int
    kind: str
    order: int
    relevance: int
    origin: str  # "search" or "index page"

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.tier, -self.relevance, self.order)


@dataclass
class _CachedPageEntry:
    page: Page | None
    error: str | None
    permanent: bool
    is_pdf: bool = False


@dataclass
class _CompletedTopic:
    topic: str
    causes: tuple[str, ...]
    evidence: Evidence


class ResearchCache:
    """Per-conversation, thread-safe cache for search queries, fetched pages, and company corpora.

    Reuses already-downloaded HTML/PDF pages across multiple research topics for the same company
    and reporting period so the same 10-K or annual report is never fetched or parsed twice.
    Permanent failures (InvalidURL, 403/404, unsupported content type) are remembered; transient
    failures are not cached.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._query_cache: dict[str, list[SearchHit]] = {}
        self._query_locks: dict[str, threading.Lock] = {}
        self._page_cache: dict[str, _CachedPageEntry] = {}
        self._page_locks: dict[str, threading.Lock] = {}
        self._corpus: dict[tuple[str, str], dict[str, tuple[_Candidate, Page]]] = {}
        self._topics: dict[tuple[str, str], list[_CompletedTopic]] = {}
        self._topic_locks: dict[tuple[str, str], threading.Lock] = {}

    def topic_lock(self, ticker: str, period_key: str) -> threading.Lock:
        key = (ticker.upper(), period_key)
        with self._lock:
            return self._topic_locks.setdefault(key, threading.Lock())

    def get_query_hits(self, query: str) -> tuple[bool, list[SearchHit] | None, threading.Lock]:
        key = " ".join(query.lower().split())
        with self._lock:
            if key in self._query_cache:
                return True, list(self._query_cache[key]), self._query_locks.setdefault(key, threading.Lock())
            return False, None, self._query_locks.setdefault(key, threading.Lock())

    def put_query_hits(self, query: str, hits: list[SearchHit]) -> None:
        key = " ".join(query.lower().split())
        with self._lock:
            self._query_cache[key] = list(hits)

    def get_page_entry(self, url: str) -> tuple[_CachedPageEntry | None, threading.Lock]:
        with self._lock:
            return self._page_cache.get(url), self._page_locks.setdefault(url, threading.Lock())

    def put_page_entry(self, url: str, entry: _CachedPageEntry) -> None:
        if entry.page is not None or entry.permanent:
            with self._lock:
                self._page_cache[url] = entry

    def add_to_corpus(self, ticker: str, period_key: str, candidate: _Candidate, page: Page) -> None:
        if not ticker:
            return
        key = (ticker.upper(), period_key)
        with self._lock:
            bucket = self._corpus.setdefault(key, {})
            bucket.setdefault(candidate.url, (candidate, page))

    def get_corpus(self, ticker: str, period_key: str) -> list[tuple[_Candidate, Page]]:
        if not ticker:
            return []
        key = (ticker.upper(), period_key)
        with self._lock:
            return list((self._corpus.get(key) or {}).values())

    def find_overlapping_topic(
        self, ticker: str, period_key: str, topic: str, causes: Sequence[str]
    ) -> _CompletedTopic | None:
        if not ticker:
            return None
        key = (ticker.upper(), period_key)
        with self._lock:
            entries = list(self._topics.get(key) or ())
        for entry in entries:
            if topics_overlap(topic, causes, entry.topic, entry.causes):
                return entry
        return None

    def record_completed_topic(
        self, ticker: str, period_key: str, topic: str, causes: Sequence[str], evidence: Evidence
    ) -> None:
        if not ticker:
            return
        key = (ticker.upper(), period_key)
        with self._lock:
            self._topics.setdefault(key, []).append(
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
        self._cumulative_seconds: float = 0.0

    def remaining_for_task(self, ticker: str) -> tuple[float | None, str | None]:
        """Return ``(task_budget_s, None)`` or ``(None, exhaustion_reason)``."""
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

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "topics_by_company": dict(self._topics_by_company),
                "cumulative_seconds": round(self._cumulative_seconds, 2),
                "max_topics_per_company": self.max_topics_per_company,
                "max_cumulative_seconds": self.max_cumulative_seconds,
            }


def _enough_official(candidates: dict[str, _Candidate], queries_done: int, capital: bool) -> bool:
    # Index pages of script-rendered investor sites count for nothing here: only documents (tier 1 or PDFs) do.
    documents = [c for c in candidates.values() if c.tier == 1 or (c.tier == 2 and urlparse(c.url).path.lower().endswith(".pdf"))]
    regulator = any(any((urlparse(c.url).hostname or "").endswith(r) for r in _REGULATORS) for c in candidates.values())
    return len(documents) >= 2 and queries_done >= 2 and (not capital or (queries_done >= 3 and regulator))


def _links_to_follow(pages: Sequence[Page], domain: str | None, period: str, known: set[str]) -> list[_Candidate]:
    """Report links on official index pages (an investor-relations 'financial reports' page links the PDF
    that a search engine may not return). Only official, report-like links for the period asked for."""
    found: dict[str, _Candidate] = {}
    for page in pages:
        for raw_url, anchor in page.links:
            url, _err = validate_and_normalize_url(raw_url)
            if url is None or url in known or url in found:
                continue
            tier, kind = classify_source(url, anchor, domain)
            label = _normalize_label(f"{anchor} {url}")
            if tier > 2 or not any(_normalize_label(w) in label for w in (*_REPORT_WORDS, *_EARNINGS_WORDS)):
                continue
            relevance = period_relevance(url, anchor, period)
            if re.search(r"\b20\d\d\b", period) and relevance < 1:
                continue  # another year's report
            found[url] = _Candidate(url, anchor, tier, kind, len(found), relevance, "index page")
    return sorted(found.values(), key=lambda c: c.key)[:MAX_LINKS_FOLLOWED]


def _build_sources_from_records(
    records: list[tuple[_Candidate, Page, list]],
    *,
    company: str,
    failed: list[dict[str, str]],
) -> list[Source]:
    records.sort(key=lambda r: r[0].key)
    sources: list[Source] = []
    fingerprints: list[tuple[set[str], str]] = []
    for candidate, page, found in records:
        texts = {re.sub(r"\W+", " ", text.lower()).strip() for text, _, _, _ in found}
        twin = next((url for seen, url in fingerprints if len(texts & seen) >= max(1, 0.6 * len(texts))), None)
        if twin:  # the same report mirrored on a wire service: keep the best-ranked copy only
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


def reuse_corpus_evidence(
    corpus: Sequence[tuple[_Candidate, Page]],
    *,
    company: str,
    topic: str,
    causes: Sequence[str],
    require_official: bool = False,
) -> Evidence | None:
    """Run targeted passage selection over already-fetched pages for a company & period.

    Returns an ``Evidence`` object (with ``reused_from_cache=True``) when matching passages exist
    (or when ``require_official`` is False and any relevant passages exist); otherwise ``None``.
    """
    if not corpus:
        return None
    t0 = time.perf_counter()
    records: list[tuple[_Candidate, Page, list]] = []
    failed: list[dict[str, str]] = []
    warnings: list[str] = []
    inspected = 0
    for candidate, page in corpus:
        if len(page.text.strip()) < 40 and not page.pages_total:
            continue
        if not names_company(page.text, company):
            continue
        inspected += 1
        if page.pages_total and page.pages_read and page.pages_read < page.pages_total:
            warnings.append(f"{candidate.url}: only {page.pages_read} of {page.pages_total} pages could be read; later pages were not searched.")
        found = select_passages_paged(page.text, topic, causes)
        if found:
            records.append((candidate, page, found))
    passage_s = time.perf_counter() - t0
    if not records:
        return None
    sources = _build_sources_from_records(records, company=company, failed=failed)
    assessment = assess_evidence(sources, causes, topic)
    if require_official and (not assessment["official_source_retrieved"] or assessment["strength"] != "supported"):
        return None
    return Evidence(
        topic=topic,
        sources=sources,
        queries=[],
        failed=failed,
        searches_failed=[],
        warnings=warnings,
        reused_from_cache=True,
        stats={
            "search_s": 0.0,
            "search_queries": 0,
            "search_cache_hits": 0,
            "search_results": 0,
            "search_retries": 0,
            "search_failures": 0,
            "url_validation_s": 0.0,
            "urls_rejected": 0,
            "html_fetch_s": 0.0,
            "pdf_fetch_s": 0.0,
            "passage_selection_s": round(passage_s, 4),
            "docs_fetched": 0,
            "docs_reused": len(corpus),
            "docs_rejected": 0,
            "docs_inspected": inspected,
            "topic_cache_hit": True,
            "fetch_retries": 0,
            "failure_reasons": [],
        },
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
    """Search, open the best candidates, follow report links on official index pages and extract passages.

    Only documents that were really opened produce evidence; a search-result snippet never does.
    Everything that could not be opened or read is listed with its reason. Respects explicit
    per-task and search time budgets and reuses cached queries/pages when ``cache`` is provided.
    """
    period_key = normalize_period(period)
    task_budget = TASK_BUDGET_SECONDS if task_budget_seconds is None else max(0.1, float(task_budget_seconds))
    search_budget = min(
        task_budget * 0.55,
        float(SEARCH_BUDGET_SECONDS if search_budget_seconds is None else search_budget_seconds),
    )
    started_mono = time.monotonic()
    task_deadline = started_mono + task_budget
    search_deadline = min(task_deadline, started_mono + search_budget)

    stats: dict[str, Any] = {
        "search_s": 0.0,
        "search_queries": 0,
        "search_cache_hits": 0,
        "search_results": 0,
        "search_retries": 0,
        "search_failures": 0,
        "url_validation_s": 0.0,
        "urls_rejected": 0,
        "html_fetch_s": 0.0,
        "pdf_fetch_s": 0.0,
        "passage_selection_s": 0.0,
        "docs_fetched": 0,
        "docs_reused": 0,
        "docs_rejected": 0,
        "docs_inspected": 0,
        "topic_cache_hit": False,
        "fetch_retries": 0,
        "failure_reasons": [],
    }
    stats_lock = threading.Lock()
    is_web_client = isinstance(client, WebClient)

    # Reuse already-fetched official documents for this company+period if they already confirm/support the topic.
    if cache is not None and ticker:
        existing_corpus = cache.get_corpus(ticker, period_key)
        if existing_corpus:
            reused = reuse_corpus_evidence(
                existing_corpus, company=company, topic=topic, causes=causes, require_official=True
            )
            if reused is not None:
                return reused

    queries = build_queries(company, domain, topic, period, causes)
    capital = is_capital_topic(topic, causes)
    candidates: dict[str, _Candidate] = {}
    searches_failed: list[str] = []
    warnings: list[str] = []
    timed_out = False
    queries_executed: list[str] = []

    search_phase_start = time.perf_counter()
    for order, query in enumerate(queries):
        if time.monotonic() > search_deadline:
            searches_failed.append(
                f"Search time budget ({search_budget:.0f} s) reached after {order} of {len(queries)} queries."
            )
            if time.monotonic() > task_deadline:
                timed_out = True
            break
        queries_executed.append(query)
        stats["search_queries"] += 1
        results: list[SearchHit] | None = None
        if cache is not None:
            hit_cached, cached_hits, q_lock = cache.get_query_hits(query)
            if hit_cached and cached_hits is not None:
                stats["search_cache_hits"] += 1
                results = cached_hits
            else:
                with q_lock:
                    hit_cached, cached_hits, _ = cache.get_query_hits(query)
                    if hit_cached and cached_hits is not None:
                        stats["search_cache_hits"] += 1
                        results = cached_hits
                    else:
                        retry_box = [0]
                        try:
                            results = (
                                client.search(query, deadline=search_deadline, retry_counter=retry_box)
                                if is_web_client else client.search(query)
                            )
                        except ResearchError as error:
                            stats["search_retries"] += retry_box[0]
                            stats["search_failures"] += 1
                            searches_failed.append(str(error))
                            stats["failure_reasons"].append(f"search:{type(error).__name__}")
                            continue
                        stats["search_retries"] += retry_box[0]
                        cache.put_query_hits(query, results)
        else:
            retry_box = [0]
            try:
                results = (
                    client.search(query, deadline=search_deadline, retry_counter=retry_box)
                    if is_web_client else client.search(query)
                )
            except ResearchError as error:
                stats["search_retries"] += retry_box[0]
                stats["search_failures"] += 1
                searches_failed.append(str(error))
                stats["failure_reasons"].append(f"search:{type(error).__name__}")
                continue
            stats["search_retries"] += retry_box[0]

        stats["search_results"] += len(results or ())
        val_t0 = time.perf_counter()
        for hit in results or ():
            norm_url, reject_reason = validate_and_normalize_url(hit.url)
            if norm_url is None:
                stats["urls_rejected"] += 1
                if reject_reason and len(stats["failure_reasons"]) < 12:
                    stats["failure_reasons"].append(reject_reason[:60])
                continue
            if norm_url not in candidates:
                tier, kind = classify_source(norm_url, hit.title, domain)
                candidates[norm_url] = _Candidate(
                    norm_url, hit.title, tier, kind, order, period_relevance(norm_url, hit.title, period), "search"
                )
        stats["url_validation_s"] += time.perf_counter() - val_t0
        if _enough_official(candidates, order + 1, capital):
            break
    stats["search_s"] = round(time.perf_counter() - search_phase_start, 4)

    ranked = sorted(candidates.values(), key=lambda c: c.key)
    if sec_user_agent("www.sec.gov") is None:  # SEC refuses undeclared clients: do not let it use up the fetch slots
        ranked = [c for c in ranked if not _is_sec_host(urlparse(c.url).hostname)] + [c for c in ranked if _is_sec_host(urlparse(c.url).hostname)]
    attempt, not_attempted_candidates = ranked[:MAX_FETCH_ATTEMPTS], ranked[MAX_FETCH_ATTEMPTS:]
    not_attempted: list[dict[str, str]] = [
        {"url": c.url, "tier": str(c.tier), "kind": c.kind, "reason": "found by search but not opened: fetch limit reached"}
        for c in not_attempted_candidates if c.tier <= 2
    ]

    def fetch_candidate(candidate: _Candidate) -> tuple[_Candidate, Page | None, str | None]:
        if cache is not None:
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
        return _fetch_uncached(candidate)

    def _fetch_uncached(candidate: _Candidate) -> tuple[_Candidate, Page | None, str | None]:
        if time.monotonic() >= task_deadline:
            return candidate, None, "research task time budget reached before fetching"
        t_start = time.perf_counter()
        retry_box = [0]
        try:
            page = (
                client.fetch(candidate.url, deadline=task_deadline, retry_counter=retry_box)
                if is_web_client else client.fetch(candidate.url)
            )
        except PermanentResearchError as error:
            elapsed = time.perf_counter() - t_start
            with stats_lock:
                stats["docs_fetched"] += 1
                stats["docs_rejected"] += 1
                stats["fetch_retries"] += retry_box[0]
                if len(stats["failure_reasons"]) < 12:
                    stats["failure_reasons"].append(f"perm:{str(error)[:60]}")
            if cache is not None:
                cache.put_page_entry(candidate.url, _CachedPageEntry(None, str(error), permanent=True))
            return candidate, None, str(error)
        except ResearchError as error:
            with stats_lock:
                stats["docs_fetched"] += 1
                stats["docs_rejected"] += 1
                stats["fetch_retries"] += retry_box[0]
                if len(stats["failure_reasons"]) < 12:
                    stats["failure_reasons"].append(f"err:{str(error)[:60]}")
            return candidate, None, str(error)
        except Exception as error:  # defensive: never let one bad URL crash the whole research batch
            msg = f"Could not fetch {candidate.url}: {type(error).__name__}: {error}"
            with stats_lock:
                stats["docs_fetched"] += 1
                stats["docs_rejected"] += 1
                if len(stats["failure_reasons"]) < 12:
                    stats["failure_reasons"].append(f"exc:{type(error).__name__}")
            if cache is not None:
                cache.put_page_entry(candidate.url, _CachedPageEntry(None, msg, permanent=True))
            return candidate, None, msg

        elapsed = time.perf_counter() - t_start
        is_pdf = page.pages_total is not None
        with stats_lock:
            stats["docs_fetched"] += 1
            stats["fetch_retries"] += retry_box[0]
            if is_pdf:
                stats["pdf_fetch_s"] += elapsed
            else:
                stats["html_fetch_s"] += elapsed
        if cache is not None:
            cache.put_page_entry(candidate.url, _CachedPageEntry(page, None, permanent=False, is_pdf=is_pdf))
            cache.add_to_corpus(ticker, period_key, candidate, page)
        return candidate, page, None

    def run_fetch_batch(batch: list[_Candidate]) -> list[tuple[_Candidate, Page | None, str | None]]:
        nonlocal timed_out
        if not batch:
            return []
        remaining = task_deadline - time.monotonic()
        if remaining <= 0.05:
            timed_out = True
            for c in batch:
                if c.tier <= 2:
                    not_attempted.append({
                        "url": c.url, "tier": str(c.tier), "kind": c.kind,
                        "reason": "research task time budget reached before fetching",
                    })
            return []
        pool = ThreadPoolExecutor(max_workers=min(4, len(batch)))
        future_map = {pool.submit(fetch_candidate, c): c for c in batch}
        done, not_done = wait(future_map.keys(), timeout=remaining)
        results: list[tuple[_Candidate, Page | None, str | None]] = []
        for fut in future_map:
            if fut in done:
                try:
                    results.append(fut.result())
                except Exception as error:
                    cand = future_map[fut]
                    results.append((cand, None, f"{type(error).__name__}: {error}"))
        if not_done:
            timed_out = True
            for fut in not_done:
                fut.cancel()
                cand = future_map[fut]
                if cand.tier <= 2:
                    not_attempted.append({
                        "url": cand.url, "tier": str(cand.tier), "kind": cand.kind,
                        "reason": "research task time budget reached before fetch completed",
                    })
                with stats_lock:
                    stats["docs_rejected"] += 1
                    if len(stats["failure_reasons"]) < 12:
                        stats["failure_reasons"].append(f"timeout:{cand.url[:50]}")
            pool.shutdown(wait=False, cancel_futures=True)
        else:
            pool.shutdown(wait=True)
        return results

    records: list[tuple[_Candidate, Page, list]] = []
    failed: list[dict[str, str]] = []
    opened: list[Page] = []

    def inspect(results: list[tuple[_Candidate, Page | None, str | None]]) -> None:
        for candidate, page, error in results:
            problem = {"url": candidate.url, "tier": str(candidate.tier), "kind": candidate.kind}
            if page is None:
                failed.append({**problem, "reason": error or "unknown"})
                continue
            if candidate.tier <= 2 and page.links:
                opened.append(page)
            if len(page.text.strip()) < 40 and not page.pages_total:
                failed.append({
                    **problem,
                    "reason": "fetched, but the page has almost no readable text (it is rendered by scripts, so its content could not be read)"
                    + (" - its report links were followed" if page.links else ""),
                })
                stats["docs_rejected"] += 1
                continue
            if not names_company(page.text, company):
                failed.append({
                    **problem,
                    "reason": "fetched, but the page does not mention the company" + (" (its report links were followed)" if page.links else ""),
                })
                stats["docs_rejected"] += 1
                continue
            stats["docs_inspected"] += 1
            if page.pages_total and page.pages_read and page.pages_read < page.pages_total:
                warnings.append(f"{candidate.url}: only {page.pages_read} of {page.pages_total} pages could be read; later pages were not searched.")
            p_t0 = time.perf_counter()
            found = select_passages_paged(page.text, topic, causes)
            stats["passage_selection_s"] += time.perf_counter() - p_t0
            if not found:
                reason = (
                    "fetched, but the page has almost no readable text (it may be rendered by scripts)"
                    if len(page.text) < 500
                    else "fetched, but no passage was relevant to the topic"
                )
                failed.append({**problem, "reason": reason + (" (an index page: its report links were followed)" if page.links else "")})
                continue
            records.append((candidate, page, found))

    inspect(run_fetch_batch(attempt))
    followed: list[_Candidate] = []
    if opened and (task_deadline - time.monotonic()) >= 3.0:
        followed = _links_to_follow(opened, domain, period, set(candidates))
        if followed:
            inspect(run_fetch_batch(followed))
            for candidate in followed:
                candidates[candidate.url] = candidate

    sources = _build_sources_from_records(records, company=company, failed=failed)
    stats["url_validation_s"] = round(stats["url_validation_s"], 4)
    stats["html_fetch_s"] = round(stats["html_fetch_s"], 4)
    stats["pdf_fetch_s"] = round(stats["pdf_fetch_s"], 4)
    stats["passage_selection_s"] = round(stats["passage_selection_s"], 4)
    if timed_out:
        warnings.append(
            f"Research task reached its {task_budget:.0f}s time budget; results are partial and uninspected claims remain UNVERIFIED HYPOTHESIS (not disproven)."
        )
    return Evidence(
        topic=topic,
        sources=sources,
        queries=queries_executed or queries,
        failed=failed,
        searches_failed=searches_failed,
        not_attempted=not_attempted,
        followed_links=[c.url for c in followed],
        warnings=warnings,
        timed_out=timed_out,
        partial=timed_out,
        stats=stats,
    )


def supporting_sources(evidence: Evidence, causes: Sequence[str]) -> list[dict[str, object]]:
    """Sources worth showing the user: a passage mentions a candidate cause, or an official
    source uses explanatory language. Others were retrieved but support nothing in particular."""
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
    """Official sources (filings, reports, releases, regulators) that were found but NOT inspected, or
    inspected only in part, each with the reason. Shown so a missing source is never mistaken for a read one."""
    problems = [{"url": f["url"], "reason": f["reason"]} for f in evidence.failed if f.get("tier", "3") in ("1", "2")]
    problems += [{"url": n["url"], "reason": n["reason"]} for n in evidence.not_attempted]
    problems += [{"url": w.split(": ", 1)[0], "reason": w.split(": ", 1)[1]} for w in evidence.warnings if ": " in w and w.startswith(("http://", "https://"))]
    return problems


def serialize_evidence(evidence: Evidence, causes: Sequence[str]) -> dict[str, object]:
    # Keep all official failed sources and at most 5 tier-3/duplicate ones to avoid bloating LLM context.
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
                "inspected": True,  # the document itself was opened and read; not a search snippet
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
