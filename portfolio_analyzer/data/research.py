"""Web research: find sources, fetch them and pull out the relevant passages.

This module only retrieves and ranks evidence; it never calculates financial
figures. Every source it returns was actually fetched, so a citation can always
be traced to real text. Sources are tiered:

1. official filings and reports (SEC filings; annual/interim reports and filings
   on the company's own domain)
2. official earnings releases, company IR pages, release wires and earnings-call
   transcripts
3. financial news and independent analysis

Whether a candidate cause is *mentioned* in the retrieved text is checked
deterministically (``assess_evidence``). Mentioned is not the same as
confirmed: the analyst must still read the passage.
"""

import ipaddress
import logging
import re
import socket
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from typing import Protocol, Sequence
from urllib.parse import urlparse

logging.getLogger("pypdf").setLevel(logging.CRITICAL)  # damaged PDFs would otherwise spam the terminal

USER_AGENT = "Mozilla/5.0 (compatible; portfolio-analyzer-course-project)"
MAX_DOWNLOAD_BYTES = 25_000_000
MAX_PDF_PAGES = 120
MAX_SOURCES = 4
MAX_FETCH_ATTEMPTS = 8
PASSAGES_PER_SOURCE = 3
PASSAGE_CHARS = 800

TIER_LABELS = {1: "official filing or report", 2: "official release, IR page or earnings material", 3: "news or analysis"}


class ResearchError(RuntimeError):
    """Raised when a search or page fetch fails."""


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    published_at: date | None
    fetched_at: datetime


class ResearchClient(Protocol):
    def search(self, query: str, max_results: int = 5) -> list[SearchHit]: ...

    def fetch(self, url: str) -> Page: ...


@dataclass
class Passage:
    id: str
    text: str
    explanatory: bool
    matched_causes: list[str]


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

    @property
    def citation(self) -> str:
        published = self.published_at.isoformat() if self.published_at else "publication date not provided"
        publisher = (urlparse(self.url).hostname or "").removeprefix("www.")
        title = re.sub(r"(?:Arrow (?:up|down))+", "", self.title or "").strip()[:110] or self.url
        return f"[{title}]({self.url}) — {publisher}, {self.kind}, {published}"


@dataclass
class Evidence:
    topic: str
    sources: list[Source]
    queries: list[str]
    failed: list[dict[str, str]]
    searches_failed: list[str]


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
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "title":
            self._in_title = True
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
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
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


def extract_html(markup: str) -> tuple[str, str, date | None]:
    """Return (title, visible text, publication date if the page states one)."""
    parser = _TextExtractor()
    parser.feed(markup)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(parser.parts))
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    published = parse_date(parser.published)
    if published is None:
        match = re.search(r'"datePublished"\s*:\s*"([^"]+)"', markup)
        published = parse_date(match.group(1)) if match else None
    return re.sub(r"\s+", " ", parser.title).strip(), text, published


def _is_public_host(host: str) -> bool:
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    return all(
        not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast)
        for ip in map(ipaddress.ip_address, addresses)
    )


class WebClient:
    """Keyless web search (DuckDuckGo via ``ddgs``) and polite page fetching."""

    _search_lock = threading.Lock()  # one search at a time: avoids rate limiting

    def __init__(self, timeout: int = 20) -> None:
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> list[SearchHit]:
        from ddgs import DDGS

        last_error: Exception | None = None
        for _ in range(2):  # the search backends are intermittently flaky
            try:
                with self._search_lock:
                    results = DDGS(timeout=10).text(query, max_results=max_results)
            except Exception as error:  # ddgs raises its own error types
                last_error = error
                continue
            return [
                SearchHit(r.get("title", ""), r["href"], r.get("body", ""))
                for r in results
                if str(r.get("href", "")).startswith(("http://", "https://"))
            ]
        raise ResearchError(f"Search failed for {query!r}: {type(last_error).__name__}: {last_error}")

    def fetch(self, url: str) -> Page:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ResearchError(f"Unsupported URL: {url}")
        if not _is_public_host(parsed.hostname):
            raise ResearchError(f"Refusing to fetch a non-public address: {parsed.hostname}")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/pdf,*/*;q=0.5"})
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                content_type = response.headers.get("Content-Type", "").lower()
                body = response.read(MAX_DOWNLOAD_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ResearchError(f"Could not fetch {url}: {type(error).__name__}: {error}") from None
        if len(body) > MAX_DOWNLOAD_BYTES:  # a truncated PDF cannot be parsed, so do not try
            raise ResearchError(f"{url} is larger than the {MAX_DOWNLOAD_BYTES // 1_000_000} MB download limit")
        now = datetime.now(timezone.utc)
        if "pdf" in content_type or url.lower().split("?")[0].endswith(".pdf"):
            return Page(url, "", _pdf_text(body, url), None, now)
        if "html" in content_type or "text" in content_type or "xml" in content_type:
            title, text, published = extract_html(body.decode("utf-8", errors="replace"))
            return Page(url, title, text, published, now)
        raise ResearchError(f"Unsupported content type {content_type!r} at {url}")


def _pdf_text(data: bytes, url: str) -> str:
    import io

    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = reader.pages[:MAX_PDF_PAGES]
        return "\n".join((page.extract_text() or "") for page in pages)
    except Exception as error:  # pypdf raises many error types on malformed files
        raise ResearchError(f"Could not read PDF {url}: {type(error).__name__}: {error}") from None


# --------------------------------------------------------------------------
# source tiers and passages

_WIRES = ("globenewswire.com", "businesswire.com", "prnewswire.com", "cision.com", "mfn.se", "q4cdn.com", "newsweb.oslobors.no")
_REPORT_WORDS = ("annual report", "10-k", "10-q", "interim report", "quarterly report", "form 10", "half-year report", "year-end report")
_EARNINGS_WORDS = ("earnings", "results", "press release", "presentation", "shareholder letter", "investor", "financial report")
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


def classify_source(url: str, title: str, company_domain: str | None) -> tuple[int, str]:
    """Tier (1 best) and a plain-language kind for a source."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    label = f"{title} {url}".lower()
    on_company_site = bool(company_domain) and (host == company_domain or host.endswith("." + company_domain))
    if host == "sec.gov" or host.endswith(".sec.gov"):
        return 1, "SEC filing"
    if on_company_site:
        if any(w in label for w in _REPORT_WORDS):
            return 1, "company annual/interim report"
        if any(w in label for w in _TRANSCRIPT_WORDS):
            return 2, "company earnings call material"
        return 2, "company investor material"
    if any(host == w or host.endswith("." + w) for w in _WIRES):
        return 2, "company release (distribution service)"
    if any(w in label for w in _TRANSCRIPT_WORDS):
        return 2, "earnings call transcript (third party)"
    return 3, "news or analysis"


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


def select_passages(text: str, topic: str, causes: Sequence[str], limit: int = PASSAGES_PER_SOURCE) -> list[tuple[str, bool, list[str]]]:
    """Up to ``limit`` passages (text, explanatory?, matched causes) most relevant
    to the topic and candidate causes. Passages are verbatim windows of text."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 25]
    topic_words = {w for w in _tokens(topic) if len(w) > 3}
    scored: list[tuple[int, int, str, bool, list[str]]] = []
    for index in range(len(sentences)):
        window = " ".join(sentences[index:index + 3])[:PASSAGE_CHARS]
        words = _tokens(window)
        matched = [c for c in causes if mentions(window, c)]
        topic_hits = len(topic_words & words)
        if not matched and topic_hits < 2:
            continue
        explanatory = bool(_EXPLANATORY.search(window))
        score = topic_hits + 3 * len(matched) + (2 if explanatory else 0) + (1 if re.search(r"\d", window) else 0)
        if score >= 4:
            scored.append((score, index, window, explanatory, matched))
    chosen: list[tuple[str, bool, list[str]]] = []
    used: list[int] = []
    for score, index, window, explanatory, matched in sorted(scored, key=lambda s: (-s[0], s[1])):
        if any(abs(index - other) < 3 for other in used):
            continue
        used.append(index)
        chosen.append((window, explanatory, matched))
        if len(chosen) == limit:
            break
    return chosen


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
        support[cause] = {
            "status": "mentioned_in_sources" if hits else "not_found_in_retrieved_sources",
            "passage_ids": [p.id for _, p in hits],
            "best_source_tier": min((s.tier for s, _ in hits), default=None),
            # The strongest label the evidence can bear; the agent may go lower, never higher.
            "max_supported_label": (
                "confirmed" if any(s.tier <= 2 and connects(p.text, cause, topic) for s, p in hits)
                else "plausible" if hits else "unconfirmed"
            ),
        }
    return {"strength": strength, "cause_support": support}


# --------------------------------------------------------------------------
# orchestration


def build_queries(company: str, domain: str | None, topic: str, period: str) -> list[str]:
    """Search queries, best sources first."""
    queries = []
    if domain:
        queries.append(f"{company} {topic} {period} site:{domain}")
    queries += [
        f"{company} {period} earnings release {topic}",
        f"{company} {period} interim report OR 10-Q OR annual report {topic}",
        f"{company} {period} earnings call transcript {topic}",
        f"{company} {topic} {period}",
    ]
    return queries


def gather_evidence(
    client: ResearchClient,
    *,
    company: str,
    domain: str | None,
    topic: str,
    causes: Sequence[str],
    period: str,
) -> Evidence:
    queries = build_queries(company, domain, topic, period)
    hits: dict[str, tuple[int, str, SearchHit, int]] = {}
    searches_failed: list[str] = []
    for order, query in enumerate(queries):
        try:
            results = client.search(query)
        except ResearchError as error:
            searches_failed.append(str(error))
            continue
        for hit in results:
            if hit.url not in hits:
                tier, kind = classify_source(hit.url, hit.title, domain)
                hits[hit.url] = (tier, kind, hit, order)
    ranked = sorted(hits.values(), key=lambda h: (h[0], h[3]))[:MAX_FETCH_ATTEMPTS]

    def fetch(item):
        try:
            return item, client.fetch(item[2].url), None
        except ResearchError as error:
            return item, None, str(error)

    sources: list[Source] = []
    failed: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (tier, kind, hit, _), page, error in pool.map(fetch, ranked):
            if page is None:
                failed.append({"url": hit.url, "reason": error or "unknown"})
                continue
            if not names_company(page.text, company):
                failed.append({"url": hit.url, "reason": "fetched, but the page does not mention the company"})
                continue
            found = select_passages(page.text, topic, causes)
            if not found or len(sources) >= MAX_SOURCES:
                if not found:
                    failed.append({"url": hit.url, "reason": "fetched, but no passage was relevant to the topic"})
                continue
            source = Source(
                id=f"S{len(sources) + 1}", url=hit.url, title=page.title or hit.title, tier=tier, kind=kind,
                published_at=page.published_at, retrieved_at=page.fetched_at,
            )
            source.passages = [
                Passage(f"{source.id}.{n}", text, explanatory, matched)
                for n, (text, explanatory, matched) in enumerate(found, 1)
            ]
            sources.append(source)
    return Evidence(topic=topic, sources=sources, queries=queries, failed=failed, searches_failed=searches_failed)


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
            "causes_mentioned": sorted({c for p in useful for c in p.matched_causes}),
        })
    return sorted(result, key=lambda r: r["tier"])


def serialize_evidence(evidence: Evidence, causes: Sequence[str]) -> dict[str, object]:
    return {
        "sources": [
            {
                "source_id": s.id,
                "title": s.title,
                "url": s.url,
                "source_tier": s.tier,
                "source_kind": s.kind,
                "published_at": s.published_at.isoformat() if s.published_at else None,
                "retrieved_at": s.retrieved_at.isoformat(),
                "citation": s.citation,
                "passages": [
                    {"passage_id": p.id, "text": p.text, "explanatory_language": p.explanatory, "matches_causes": p.matched_causes}
                    for p in s.passages
                ],
            }
            for s in evidence.sources
        ],
        "evidence_assessment": assess_evidence(evidence.sources, causes, evidence.topic),
        "searches": evidence.queries,
        "search_failures": evidence.searches_failed,
        "unusable_sources": evidence.failed,
    }
