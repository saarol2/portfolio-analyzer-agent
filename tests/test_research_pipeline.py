"""Offline tests for the research pipeline: opening HTML and PDF documents, extracting passages with
their page numbers, prioritising official sources, following report links on index pages, reporting
what could not be inspected, and carrying source URLs and evidence labels through to the final answer.
No test touches the network."""

import asyncio
import io
import os
import sys
import unittest
import urllib.error
from datetime import date
from types import SimpleNamespace
from unittest import mock

from portfolio_analyzer.data import research
from portfolio_analyzer.data.research import (
    Page, ResearchError, SearchHit, WebClient, assess_evidence, build_queries, classify_source, extract_page,
    gather_evidence, inspection_problems, is_search_redirect, period_relevance, select_passages_paged,
    serialize_evidence,
)
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.tools.financial_tools import make_financial_tools

import test_orchestration as orchestration
from fakes import NOW, FakeResearch, make_data
from test_tools import context, tool

pypdf_missing = False
try:
    import pypdf  # noqa: F401
except ImportError:  # pragma: no cover
    pypdf_missing = True

COMPANY, DOMAIN = "Essity Aktiebolag (publ)", "essity.com"
TOPIC = "discontinued operations"
CAUSES = ["discontinued operations", "non-controlling interests"]
ANNUAL = "https://assets.www.essity.com/essity/Annual-Report-2025-print.pdf"
OLD_ANNUAL = "https://assets.www.essity.com/essity/Annual-Report-2024-print.pdf"
HUB = "https://www.essity.com/investors/reports-and-presentations/financial-reports"
NEWS = "https://news.example/essity-profit"
NOTE = (
    "Essity sold its stake in the Vinda business during the year and reports it as a discontinued operation. "
    "Profit from discontinued operations attributable to owners of the Parent company was SEK 8,919m. "
)


def make_pdf(pages: list[str], title: str | None = None, created: str | None = None) -> bytes:
    """A small but valid PDF with one text block per page (so pypdf has real text to extract)."""
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>".encode())
        lines = "".join(f"({line.replace(chr(92), '').replace('(', '[').replace(')', ']')}) Tj T* " for line in text.split("\n"))
        stream = f"BT /F1 9 Tf 40 750 Td 11 TL {lines}ET".encode("latin-1", "replace")
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    info = ""
    if title or created:
        objects.append(f"<< /Title ({title or ''}) /CreationDate ({created or ''}) >>".encode())
        info = f" /Info {len(objects)} 0 R"
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R{info} >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


class FakeResponse:
    def __init__(self, body: bytes, content_type: str) -> None:
        self._body, self.headers = body, {"Content-Type": content_type}

    def read(self, limit: int = -1) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def fetch_with(body: bytes, content_type: str, url: str = "https://www.essity.com/doc", seen: list | None = None):
    def opener(request, timeout=None):
        if seen is not None:
            seen.append(request)
        return FakeResponse(body, content_type)

    with mock.patch.object(research, "_is_public_host", return_value=True), mock.patch("urllib.request.urlopen", opener):
        return WebClient().fetch(url)


# --------------------------------------------------------------------------------------
# Opening HTML and PDF documents

class HtmlRetrievalTests(unittest.TestCase):
    MARKUP = (
        '<html><head><title>Essity - Financial reports</title>'
        '<meta property="article:published_time" content="2026-02-24T08:00:00Z"></head><body>'
        '<nav><a href="/menu">Menu</a></nav><h1>Reports</h1>'
        '<p>The Annual Report 2025 is available.</p>'
        '<a href="/media/annual-report-2025.pdf">Annual Report 2025</a> <a href="https://x.example/a">Other</a>'
        '<script>var hidden = "not text";</script></body></html>'
    )

    def test_title_date_text_and_absolute_links_are_extracted(self) -> None:
        title, text, published, links = extract_page(self.MARKUP, "https://www.essity.com/investors/")
        self.assertEqual(title, "Essity - Financial reports")
        self.assertEqual(published, date(2026, 2, 24))
        self.assertIn("The Annual Report 2025 is available.", text)
        self.assertNotIn("not text", text)
        self.assertIn(("https://www.essity.com/media/annual-report-2025.pdf", "Annual Report 2025"), links)
        self.assertIn(("https://www.essity.com/menu", "Menu"), links)  # navigation links are kept for index-page following

    def test_fetch_returns_a_page_with_metadata_and_links(self) -> None:
        page = fetch_with(self.MARKUP.encode(), "text/html; charset=utf-8")
        self.assertEqual((page.title, page.published_at, page.date_source), ("Essity - Financial reports", date(2026, 2, 24), "page metadata"))
        self.assertTrue(any(url.endswith("annual-report-2025.pdf") for url, _ in page.links))
        self.assertIsNone(page.pages_total)

    def test_an_unsupported_content_type_is_an_explicit_error(self) -> None:
        with self.assertRaises(ResearchError) as caught:
            fetch_with(b"\x00\x01", "image/png")
        self.assertIn("Unsupported content type", str(caught.exception))

    def test_http_errors_are_reported_with_the_status(self) -> None:
        def opener(request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

        with mock.patch.object(research, "_is_public_host", return_value=True), mock.patch("urllib.request.urlopen", opener):
            with self.assertRaises(ResearchError) as caught:
                WebClient().fetch("https://www.essity.com/gone.pdf")
        self.assertIn("404", str(caught.exception))

    def test_private_addresses_are_refused(self) -> None:
        with mock.patch.object(research, "_is_public_host", return_value=False):
            with self.assertRaises(ResearchError):
                WebClient().fetch("http://intranet.local/x")


@unittest.skipIf(pypdf_missing, "pypdf is not installed")
class PdfRetrievalTests(unittest.TestCase):
    def test_pdf_text_keeps_page_boundaries_title_and_date(self) -> None:
        pdf = make_pdf(["Cover page of the report.", NOTE], title="Annual Report 2025", created="D:20260227101500+01'00'")
        page = fetch_with(pdf, "application/pdf", ANNUAL)
        self.assertEqual((page.pages_read, page.pages_total), (2, 2))
        self.assertEqual(page.title, "Annual Report 2025")
        self.assertEqual((page.published_at, page.date_source), (date(2026, 2, 27), "PDF metadata"))
        self.assertEqual(len(page.text.split("\f")), 2)
        self.assertIn("discontinued operation", page.text.split("\f")[1])

    def test_a_pdf_served_as_octet_stream_is_recognised_by_its_signature(self) -> None:
        page = fetch_with(make_pdf([NOTE]), "application/octet-stream", "https://www.essity.com/download?id=7")
        self.assertEqual(page.pages_total, 1)
        self.assertIn("discontinued", page.text)

    def test_the_financial_statements_at_the_back_of_a_long_report_are_read_and_cited_by_page(self) -> None:
        filler = [f"Sustainability section page {n} with no financial content to speak of." for n in range(1, 150)]
        page = fetch_with(make_pdf([*filler, NOTE]), "application/pdf", ANNUAL)  # 150 pages: beyond the former 120-page cap
        self.assertEqual((page.pages_read, page.pages_total), (150, 150))
        found = select_passages_paged(page.text, TOPIC, CAUSES)
        self.assertTrue(found)
        self.assertEqual({number for *_, number in found}, {150})

    def test_a_partly_read_pdf_is_reported_not_presented_as_complete(self) -> None:
        pdf = make_pdf([NOTE, "More text about other matters entirely.", "Third page.", "Fourth page.", "Fifth page."])
        with mock.patch.object(research, "MAX_PDF_PAGES", 2):
            page = fetch_with(pdf, "application/pdf", ANNUAL)
        self.assertEqual((page.pages_read, page.pages_total), (2, 5))
        evidence = gather_evidence(
            FakeResearch([SearchHit("Annual Report 2025", ANNUAL)], {ANNUAL: page}),
            company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertEqual(evidence.sources[0].document_pages, "pages 1-2 of 5 read")
        self.assertTrue(any("only 2 of 5 pages" in w for w in evidence.warnings))
        self.assertTrue(any("later pages were not searched" in p["reason"] for p in inspection_problems(evidence)))
        self.assertEqual(serialize_evidence(evidence, CAUSES)["sources"][0]["document_pages_read"], "pages 1-2 of 5 read")

    def test_an_unparseable_pdf_is_an_explicit_failure_never_a_source(self) -> None:
        with self.assertRaises(ResearchError) as caught:
            fetch_with(b"%PDF-1.4\nthis is not a pdf at all", "application/pdf", ANNUAL)
        self.assertIn("Could not read PDF", str(caught.exception))

    def test_a_pdf_without_text_is_reported_as_unreadable(self) -> None:
        with self.assertRaises(ResearchError) as caught:
            fetch_with(make_pdf([""]), "application/pdf", ANNUAL)
        self.assertIn("no extractable text", str(caught.exception))


class SecAccessTests(unittest.TestCase):
    URL = "https://www.sec.gov/Archives/edgar/data/1/10k.htm"

    def forbidden(self, seen: list):
        def opener(request, timeout=None):
            seen.append(request)
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)

        return opener

    def test_a_blocked_sec_fetch_names_the_missing_declaration(self) -> None:
        seen: list = []
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(research, "_is_public_host", return_value=True), \
                mock.patch("urllib.request.urlopen", self.forbidden(seen)):
            os.environ.pop("SEC_USER_AGENT", None)
            with self.assertRaises(ResearchError) as caught:
                WebClient().fetch(self.URL)
        self.assertIn("SEC_USER_AGENT", str(caught.exception))

    def test_the_declared_user_agent_is_sent_to_sec_hosts_only(self) -> None:
        seen: list = []
        with mock.patch.dict(os.environ, {"SEC_USER_AGENT": "Example Researcher researcher@example.org"}), \
                mock.patch.object(research, "_is_public_host", return_value=True):
            fetch_with(b"<html><title>10-K</title><p>Annual report text of the company.</p></html>", "text/html", self.URL, seen)
            fetch_with(b"<html><title>x</title><p>Some other page of text here.</p></html>", "text/html", "https://www.essity.com/x", seen)
        self.assertEqual(seen[0].get_header("User-agent"), "Example Researcher researcher@example.org")
        self.assertNotIn("researcher@example.org", seen[1].get_header("User-agent"))


class SearchResultTests(unittest.TestCase):
    def test_advertisement_and_engine_redirects_are_not_sources(self) -> None:
        self.assertTrue(is_search_redirect("https://www.bing.com/aclick?ld=abc&u=xyz"))
        self.assertTrue(is_search_redirect("https://duckduckgo.com/y.js?ad=1"))
        self.assertFalse(is_search_redirect("https://www.essity.com/investors"))
        self.assertFalse(is_search_redirect("https://docs.google.com/document/d/1"))

    def test_web_search_drops_them_before_ranking(self) -> None:
        rows = [{"title": "ad", "href": "https://www.bing.com/aclick?ld=1", "body": ""},
                {"title": "Report", "href": ANNUAL, "body": "snippet"}]
        fake = SimpleNamespace(DDGS=lambda timeout=10: SimpleNamespace(text=lambda q, max_results=5: rows))
        with mock.patch.dict(sys.modules, {"ddgs": fake}):
            hits = WebClient().search("essity annual report")
        self.assertEqual([h.url for h in hits], [ANNUAL])

    def test_no_results_found_exception_returns_empty_without_failing(self) -> None:
        calls: list[str] = []

        def fake_text(q, max_results=5, backend="auto"):
            calls.append(backend)
            raise RuntimeError("No results found.")

        fake = SimpleNamespace(DDGS=lambda timeout=6: SimpleNamespace(text=fake_text))
        client = WebClient(backends=("yahoo", "brave"))
        with mock.patch.dict(sys.modules, {"ddgs": fake}):
            self.assertEqual(client.search("narrow query 1"), [])
            self.assertEqual(client.search("narrow query 2"), [])
        self.assertEqual(calls, ["yahoo", "yahoo", "brave"])

    def test_timed_out_backend_retries_then_falls_back_and_cools_down(self) -> None:
        calls: list[str] = []

        def fake_text(q, max_results=5, backend="auto"):
            calls.append(backend)
            if backend == "duckduckgo":
                raise RuntimeError("operation timed out")
            return [{"title": "Report", "href": ANNUAL, "body": "snippet"}]

        fake = SimpleNamespace(DDGS=lambda timeout=3: SimpleNamespace(text=fake_text))
        client = WebClient(backends=("duckduckgo", "yahoo"))
        with mock.patch.dict(sys.modules, {"ddgs": fake}):
            first = client.search("q1")
            second = client.search("q2")
            third = client.search("q3")
        self.assertEqual([h.url for h in first], [ANNUAL])
        self.assertEqual([h.url for h in second], [ANNUAL])
        self.assertEqual([h.url for h in third], [ANNUAL])
        # After 3 consecutive duckduckgo timeouts (2 on q1 + 2 on q2 -> cooldown at 3), q3 goes straight to yahoo.
        self.assertEqual(calls, ["duckduckgo", "duckduckgo", "yahoo", "duckduckgo", "duckduckgo", "yahoo", "yahoo"])

    def test_build_queries_compacts_verbose_period_phrases(self) -> None:
        q_ttm = build_queries("Alphabet Inc.", "abc.xyz", "non-operating gains", "trailing 12 months ending 2026-09-30")
        self.assertTrue(all("trailing 12 months" not in q.lower() for q in q_ttm))
        self.assertIn("2026", q_ttm[0])
        q_qtr = build_queries("Alphabet Inc.", "abc.xyz", "net income decline", "quarter ending 2026-09-30")
        self.assertIn("Q3 2026", q_qtr[0])
        self.assertIn("quarterly report 10-Q Q3 2026", q_qtr[2])

    def test_research_section_distinguishes_search_failure_from_no_sources(self) -> None:
        from portfolio_analyzer.tools import state as st

        state = {
            st.RESEARCH_LOG: [
                {
                    "company": "Alphabet Inc.",
                    "symbol": "GOOGL",
                    "topic": "capital expenditure",
                    "period": "full year 2025",
                    "causes": {"data centers": "unconfirmed"},
                    "supporting": [],
                    "official_source_retrieved": False,
                    "problems": [],
                    "timed_out": False,
                    "budget_exhausted": False,
                    "search_failed": True,
                }
            ]
        }
        section = st.research_section("", state, 0)
        self.assertIn("web search failed or timed out", section)
        self.assertIn("UNVERIFIED HYPOTHESIS", section)


# --------------------------------------------------------------------------------------
# Official-source prioritisation

class SourcePriorityTests(unittest.TestCase):
    def test_a_hyphenated_report_url_on_the_company_site_is_an_official_report(self) -> None:
        self.assertEqual(classify_source(ANNUAL, "", DOMAIN)[0], 1)
        self.assertEqual(classify_source("https://assets.www.essity.com/x/Arsredovisning-2025.pdf", "", DOMAIN)[0], 1)

    def test_reports_on_an_investor_relations_platform_are_the_companys_own_documents(self) -> None:
        url = "https://s206.q4cdn.com/479360582/files/doc_financials/2025/q4/GOOG-10-K-2025.pdf"
        self.assertEqual(classify_source(url, "", "abc.xyz"), (1, "company annual/interim report (hosted on an investor-relations platform)"))
        self.assertEqual(classify_source("https://s206.q4cdn.com/x/2025q4-earnings-release.pdf", "", "abc.xyz")[0], 2)
        self.assertEqual(classify_source("https://www.stocklight.com/x/10K-2025.pdf", "", "abc.xyz")[0], 3)

    def test_sec_and_regulators_are_official_and_look_alike_hosts_are_not(self) -> None:
        self.assertEqual(classify_source("https://www.sec.gov/Archives/x/goog-20251231.htm", "", "abc.xyz")[0], 1)
        self.assertEqual(classify_source("https://www.federalreserve.gov/publications/files/scb.pdf", "", "jpmorganchase.com")[0], 1)
        self.assertEqual(classify_source("https://essity.com.evil.example/annual-report-2025.pdf", "", DOMAIN)[0], 3)

    def test_a_third_party_transcript_summary_is_not_an_official_source_and_its_links_are_not_followed(self) -> None:
        url = "https://www.gurufocus.com/news/1/jpmorgan-q3-2026-earnings-call-highlights"
        self.assertEqual(classify_source(url, "JPM Q3 2026 Earnings Call Highlights", "jpmorganchase.com")[0], 3)
        page = Page(url, "JPM Q3 2026 Earnings Call Highlights", "JPMorgan Chase reported a CET1 capital ratio of 13.9% in the quarter. " * 3, None, NOW,
                    links=(("https://www.gurufocus.com/dcf-calculator-earnings", "DCF earnings results"),))
        evidence = gather_evidence(FakeResearch([SearchHit("Highlights", url)], {url: page}), company="JPMorgan Chase & Co.",
                                   domain="jpmorganchase.com", topic="CET1 capital ratio", causes=["CET1 ratio"], period="Q3 2026")
        self.assertFalse(assess_evidence(evidence.sources, ["CET1 ratio"], "CET1 capital ratio")["official_source_retrieved"])
        self.assertEqual(evidence.followed_links, [])

    def test_the_right_years_report_outranks_another_years(self) -> None:
        self.assertGreater(period_relevance(ANNUAL, "", "full year 2025"), period_relevance(OLD_ANNUAL, "", "full year 2025"))
        self.assertGreater(period_relevance("https://x/q3-2026-earnings-release.pdf", "", "Q3 2026"),
                           period_relevance("https://x/annual-report-2026.pdf", "", "Q3 2026") - 1)

    def test_official_documents_come_first_whatever_the_search_order(self) -> None:
        news_page = Page(NEWS, "Essity profit", "Essity profit fell as discontinued operations weighed. " * 3, date(2026, 3, 1), NOW)
        report = Page(ANNUAL, "Annual Report 2025", NOTE * 3, date(2026, 2, 27), NOW)
        client = FakeResearch([SearchHit("news", NEWS), SearchHit("Annual Report 2025", ANNUAL)], {NEWS: news_page, ANNUAL: report})
        evidence = gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertEqual([(s.id, s.tier, s.url) for s in evidence.sources], [("S1", 1, ANNUAL), ("S2", 3, NEWS)])
        self.assertEqual(evidence.sources[0].publisher, COMPANY)
        self.assertEqual(evidence.sources[1].publisher, "news.example")

    def test_the_same_report_mirrored_elsewhere_is_listed_once(self) -> None:
        mirror = "https://mb.cision.com/Main/15798/4316070/3962580.pdf"
        text = NOTE * 3
        client = FakeResearch([SearchHit("Annual Report 2025", ANNUAL), SearchHit("Essity annual report 2025", mirror)],
                              {ANNUAL: Page(ANNUAL, "Annual Report 2025", text, None, NOW), mirror: Page(mirror, "Essity annual report 2025", text, None, NOW)})
        evidence = gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertEqual([s.url for s in evidence.sources], [ANNUAL])
        self.assertTrue(any("identical passages" in f["reason"] for f in evidence.failed))
        self.assertEqual(inspection_problems(evidence), [])  # a duplicate is not a missing source

    def test_search_stops_once_enough_official_documents_are_found(self) -> None:
        pages = {u: Page(u, "Annual report", NOTE * 3, None, NOW) for u in (ANNUAL, OLD_ANNUAL)}
        client = FakeResearch([SearchHit("a", ANNUAL), SearchHit("b", OLD_ANNUAL)], pages)
        gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertEqual(len(client.queries), 2)  # not all eight

    def test_queries_are_short_and_plain(self) -> None:
        long_topic = "income statement: net income attributable to owners of the parent, non-controlling interests, discontinued operations"
        queries = build_queries(COMPANY, DOMAIN, long_topic, "full year 2025")
        self.assertTrue(all(" OR " not in q for q in queries))
        self.assertLessEqual(max(len(q.split()) for q in queries), 22)
        self.assertIn("annual report 2025 site:essity.com", queries[1])


class IndexPageTests(unittest.TestCase):
    HUB_HTML = (
        "<html><title>Financial reports</title><body><p>Essity publishes its financial reports and presentations here.</p>"
        '<a href="/essity/Annual-Report-2025-print.pdf">Annual Report 2025</a>'
        '<a href="/essity/Annual-Report-2024-print.pdf">Annual Report 2024</a>'
        '<a href="/essity/logo.png">Annual Report 2025 cover</a>'
        '<a href="https://shop.example/annual-report-2025">Annual Report 2025 shop</a>'
        "</body></html>"
    )

    def hub_page(self, html: str = HUB_HTML) -> Page:
        title, text, published, links = extract_page(html, "https://assets.www.essity.com/index")
        return Page(HUB, title, text, published, NOW, links=tuple(links))

    def test_report_links_on_an_official_index_page_are_followed(self) -> None:
        report = Page(ANNUAL, "Annual Report 2025", "\f".join(["Intro page text for the report.", NOTE * 2]), date(2026, 2, 27), NOW, pages_read=2, pages_total=2)
        client = FakeResearch([SearchHit("Financial reports", HUB)], {HUB: self.hub_page(), ANNUAL: report})
        evidence = gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertEqual(evidence.followed_links, [ANNUAL])  # not the 2024 report, the image or the third-party shop
        source = evidence.sources[0]
        self.assertEqual((source.url, source.tier, source.passages[0].page), (ANNUAL, 1, 2))
        self.assertTrue(any(f["url"] == HUB and "report links were followed" in f["reason"] for f in evidence.failed))

    def test_a_script_rendered_index_page_is_reported_as_unreadable_and_its_links_are_still_used(self) -> None:
        empty = Page(HUB, "Investor Relations", "", None, NOW, links=((ANNUAL, "Annual Report 2025"),))
        report = Page(ANNUAL, "Annual Report 2025", NOTE * 3, None, NOW)
        client = FakeResearch([SearchHit("IR", HUB)], {HUB: empty, ANNUAL: report})
        evidence = gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        reason = next(f["reason"] for f in evidence.failed if f["url"] == HUB)
        self.assertIn("rendered by scripts", reason)
        self.assertNotIn("does not mention the company", reason)
        self.assertEqual([s.url for s in evidence.sources], [ANNUAL])


class CapitalSourceTests(unittest.TestCase):
    JPM, JPM_DOMAIN = "JPMorgan Chase & Co.", "jpmorganchase.com"
    SUPPLEMENT = "https://www.jpmorganchase.com/content/dam/jpmc/investor-relations/3rd-quarter/c89c.pdf"
    PRESS = "https://www.jpmorganchase.com/content/dam/jpmc/investor-relations/3rd-quarter/6c1f.pdf"
    TENQ = "https://www.sec.gov/Archives/edgar/data/19617/000162828026069523/jpm-20260930.htm"
    FED = "https://www.federalreserve.gov/publications/files/scb-2026.pdf"
    CET1 = "JPMorgan Chase common equity Tier 1 (CET1) capital ratio - Standardized 13.9% 14.2% 14.8% for the quarter ended September 30, 2026. " * 2

    def run_research(self, hits, pages, env=None):
        client = FakeResearch([SearchHit(title, url) for title, url in hits], pages)
        with mock.patch.dict(os.environ, env or {}):
            if not env:
                os.environ.pop("SEC_USER_AGENT", None)
            evidence = gather_evidence(client, company=self.JPM, domain=self.JPM_DOMAIN, topic="common equity Tier 1 capital ratio",
                                       causes=["CET1 ratio"], period="Q3 2026")
        return evidence, client

    def test_unreadable_sec_urls_do_not_use_up_the_fetch_slots_of_readable_company_documents(self) -> None:
        sec = [(f"10-Q part {n}", f"https://www.sec.gov/Archives/edgar/data/19617/00016282802606952{n}/jpm-{n}.htm") for n in range(6)]
        company = [("3Q26 Earnings Supplement", self.SUPPLEMENT), ("3Q26 Earnings Press Release", self.PRESS)]
        pages = {self.SUPPLEMENT: Page(self.SUPPLEMENT, "3Q26 Earnings Supplement", self.CET1, date(2026, 10, 12), NOW),
                 self.PRESS: Page(self.PRESS, "3Q26 Earnings Press Release", "JPMorgan Chase reported a CET1 capital ratio of 13.9% in the quarter. " * 3, date(2026, 10, 12), NOW)}
        evidence, client = self.run_research([*sec, *company], pages)  # no SEC_USER_AGENT configured: sec.gov cannot be read
        self.assertEqual({s.url for s in evidence.sources}, {self.SUPPLEMENT, self.PRESS})
        self.assertTrue(all(f["url"].startswith("https://www.sec.gov") for f in evidence.failed))

    def test_a_blocked_sec_filing_is_named_with_the_declaration_hint_and_never_described(self) -> None:
        evidence, _ = self.run_research([("10-Q", self.TENQ)], {})
        problem = inspection_problems(evidence)[0]
        self.assertEqual(problem["url"], self.TENQ)
        self.assertEqual(evidence.sources, [])

    def test_companys_files_on_its_ir_platform_are_attributed_to_the_company(self) -> None:
        url = "https://s206.q4cdn.com/479360582/files/doc_events/2026/Feb/04/2025_Q4_Earnings_Transcript.pdf"
        tier, kind = classify_source(url, "", "abc.xyz")
        self.assertEqual(tier, 2)
        self.assertEqual(research.publisher_name(url, kind, "Alphabet Inc."), "Alphabet Inc.")
        self.assertEqual(research.publisher_name("https://www.sec.gov/Archives/x.htm", "SEC filing", "Alphabet Inc."), "U.S. Securities and Exchange Commission")


# --------------------------------------------------------------------------------------
# What could not be inspected

class InaccessibleSourceTests(unittest.TestCase):
    def test_an_official_document_that_cannot_be_opened_is_listed_with_its_reason_and_yields_no_evidence(self) -> None:
        snippet = "Essity reported discontinued operations of SEK 8,919m in 2025."
        client = FakeResearch([SearchHit("Annual Report 2025", ANNUAL, snippet)], {})  # fetching raises ResearchError
        evidence = gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertEqual(evidence.sources, [])  # a search snippet is not the document
        self.assertEqual(inspection_problems(evidence)[0]["url"], ANNUAL)
        self.assertIn("cannot fetch", inspection_problems(evidence)[0]["reason"])
        out = serialize_evidence(evidence, CAUSES)
        self.assertEqual(out["evidence_assessment"]["strength"], "none")
        self.assertFalse(out["evidence_assessment"]["official_source_retrieved"])
        self.assertNotIn("8,919", str(out["sources"]))
        self.assertEqual(out["official_sources_not_inspected"][0]["url"], ANNUAL)

    def test_inspection_problems_hides_routine_skips_when_official_sources_exist(self) -> None:
        from portfolio_analyzer.data.research import Evidence, Source

        official = Source("S1", ANNUAL, "Annual Report 2025", 1, "company annual/interim report", None, NOW)
        evidence = Evidence(
            topic=TOPIC,
            sources=[official],
            queries=[],
            searches_failed=[],
            failed=[
                {"url": HUB, "tier": "2", "kind": "company investor material", "reason": "fetched, but the page has almost no readable text - its report links were followed"},
                {"url": OLD_ANNUAL, "tier": "1", "kind": "company annual/interim report", "reason": "opened and relevant, but not used: the limit of 4 sources was reached"},
                {"url": "https://www.sec.gov/blocked.htm", "tier": "1", "kind": "SEC filing", "reason": "Could not fetch: HTTP Error 403"},
            ],
            not_attempted=[
                {"url": "https://www.essity.com/extra.pdf", "tier": "1", "kind": "company annual/interim report", "reason": "found by search but not opened: fetch limit reached"},
            ],
            warnings=[f"{ANNUAL}: only 300 of 400 pages could be read; later pages were not searched."],
        )
        urls = [p["url"] for p in inspection_problems(evidence)]
        self.assertEqual(urls, ["https://www.sec.gov/blocked.htm", ANNUAL])

    def test_a_failed_search_is_reported_and_the_research_still_uses_what_it_has(self) -> None:
        client = FakeResearch([], {}, search_error=ResearchError("Search failed: TimeoutException"))
        evidence = gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertTrue(evidence.searches_failed)
        self.assertEqual(evidence.sources, [])

    def test_official_candidates_beyond_the_fetch_limit_are_named_not_hidden(self) -> None:
        urls = [f"https://assets.www.essity.com/essity/Annual-Report-2025-part{n}.pdf" for n in range(12)]
        client = FakeResearch([SearchHit(f"Annual Report 2025 part {n}", u) for n, u in enumerate(urls)], {})
        evidence = gather_evidence(client, company=COMPANY, domain=DOMAIN, topic=TOPIC, causes=CAUSES, period="full year 2025")
        self.assertEqual(len(evidence.not_attempted), 12 - research.MAX_FETCH_ATTEMPTS)
        self.assertTrue(all("not opened" in n["reason"] for n in evidence.not_attempted))

    def test_the_tool_tells_the_model_which_official_sources_were_not_inspected(self) -> None:
        data, *_ = make_data(research_client=FakeResearch([SearchHit("Annual Report 2025", "https://www.aaa.com/annual-report-2025.pdf")], {}))
        ctx = context()
        result = asyncio.run(tool(make_financial_tools(data), "research_financial_development")(
            "AAA", "capital expenditures", ["data centers"], ctx, "full year 2025"))
        self.assertEqual(result["status"], "no_evidence_found")
        self.assertEqual(result["official_sources_not_inspected"][0]["url"], "https://www.aaa.com/annual-report-2025.pdf")
        self.assertIn("NOT (fully) inspected", result["guidance"])


# --------------------------------------------------------------------------------------
# Passages and evidence labels from what was actually read

class PassageSelectionTests(unittest.TestCase):
    TABLE = "Of which, discontinued operations 8,458 653 Total comprehensive income attributable to owners 5,734 24,719 8,617"

    def test_the_explanatory_note_is_selected_next_to_the_table_row_and_carries_its_page(self) -> None:
        text = "\f".join(["Front page of the report.", self.TABLE, "Other pages follow here with nothing relevant to say.", NOTE])
        found = select_passages_paged(text, TOPIC, ["discontinued operations"])
        pages = {number: window for window, _, _, number in found}
        self.assertIn(2, pages)
        self.assertIn(4, pages)
        self.assertIn("sold its stake in the Vinda business", pages[4])

    def test_html_passages_have_no_page_number(self) -> None:
        found = select_passages_paged(NOTE * 2, TOPIC, ["discontinued operations"])
        self.assertTrue(found)
        self.assertTrue(all(number is None for *_, number in found))


class EvidenceLabelTests(unittest.TestCase):
    def source(self, tier: int, url: str, text: str):
        source = research.Source("S1", url, "t", tier, "k", None, NOW)
        source.passages = [research.Passage("S1.1", text, True, ["discontinued operations"], 3)]
        return source

    def test_a_stated_figure_in_an_official_document_is_fact_supported_but_not_a_proven_cause(self) -> None:
        figure = self.source(1, ANNUAL, "Profit from discontinued operations attributable to owners of the Parent company 8,919 114")
        support = assess_evidence([figure], ["discontinued operations"], "net income")["cause_support"]["discontinued operations"]
        self.assertEqual(support["fact_support"], "stated_in_official_source")
        self.assertEqual(support["max_supported_label"], "plausible")  # no causal sentence: INTERPRETATION, not CONFIRMED
        self.assertEqual(support["evidence_label"], "INTERPRETATION")

    def test_an_explicit_causal_statement_in_an_official_document_confirms_the_cause(self) -> None:
        text = "Net income decreased due to discontinued operations following the sale of the business in the year."
        support = assess_evidence([self.source(1, ANNUAL, text)], ["discontinued operations"], "net income decreased")["cause_support"]["discontinued operations"]
        self.assertEqual((support["max_supported_label"], support["evidence_label"]), ("confirmed", "CONFIRMED"))

    def test_the_same_causal_statement_from_news_never_confirms(self) -> None:
        text = "Net income decreased due to discontinued operations following the sale of the business in the year."
        support = assess_evidence([self.source(3, NEWS, text)], ["discontinued operations"], "net income decreased")["cause_support"]["discontinued operations"]
        self.assertEqual((support["max_supported_label"], support["fact_support"]), ("plausible", "mentioned_in_news_or_analysis_only"))

    def test_a_hedged_forward_looking_statement_does_not_confirm(self) -> None:
        text = "Net income may decrease due to discontinued operations if the sale is completed."
        support = assess_evidence([self.source(1, ANNUAL, text)], ["discontinued operations"], "net income")["cause_support"]["discontinued operations"]
        self.assertEqual(support["evidence_label"], "INTERPRETATION")

    def test_a_cause_absent_from_every_inspected_passage_is_an_unverified_hypothesis(self) -> None:
        support = assess_evidence([self.source(1, ANNUAL, NOTE)], ["currency effects"], "net income")["cause_support"]["currency effects"]
        self.assertEqual((support["evidence_label"], support["fact_support"]), ("UNVERIFIED HYPOTHESIS", "not_found"))


# --------------------------------------------------------------------------------------
# Source URLs through the agent workflow

class InstructionTests(unittest.TestCase):
    def test_the_financial_instruction_defines_what_counts_as_inspected_and_how_to_label(self) -> None:
        from portfolio_analyzer.agents import financial
        text = " ".join(financial.INSTRUCTION.split())
        for phrase in ("only documents in `sources` were opened and read", "official_sources_not_inspected", "fact_support",
                       "Management's explanation", "INTERPRETATION unless the document draws it",
                       "CONFIRMED, INTERPRETATION, or UNVERIFIED HYPOTHESIS"):
            self.assertIn(phrase, text)


class UrlPreservationTests(unittest.IsolatedAsyncioTestCase):
    setUp = orchestration.ConversationTests.setUp
    tearDown = orchestration.ConversationTests.tearDown
    chat = orchestration.ConversationTests.chat

    async def test_the_official_report_url_page_and_label_reach_the_final_answer_without_the_model_repeating_them(self) -> None:
        url = "https://assets.www.aaa.com/aaa/Annual-Report-2025.pdf"
        text = "\f".join(["Cover.", "Capital expenditures increased due to investments in data centers and technical infrastructure. " * 2])
        page = Page(url, "Annual Report 2025", text, date(2026, 2, 27), NOW, pages_read=2, pages_total=2, date_source="PDF metadata")
        chat = await self.chat(research_client=FakeResearch([SearchHit("Annual Report 2025", url)], {url: page}))
        result = await chat.ask("Explain AAA's capital expenditure increase")
        self.assertIn(f"]({url})", result.text)
        self.assertIn("(p. 2)", result.text)
        self.assertIn("2026-02-27", result.text)
        self.assertIn("at most CONFIRMED: data centers", result.text)
        self.assertNotIn("no official filing", result.text)
        self.assertEqual(result.unverified_links, [])

    async def test_an_official_source_that_could_not_be_opened_is_named_in_the_final_answer(self) -> None:
        good = "https://news.example/aaa-capex"
        blocked = "https://www.aaa.com/annual-report-2025.pdf"
        news = Page(good, "AAA capex", "AAA said capital expenditures rose because of investments in data centers. " * 3, None, NOW)
        chat = await self.chat(research_client=FakeResearch([SearchHit("n", good), SearchHit("AAA annual report 2025", blocked)], {good: news}))
        result = await chat.ask("Explain AAA's capital expenditure increase")
        self.assertIn(f"NOT inspected / only partly inspected: {blocked}", result.text)
        self.assertIn("cannot fetch", result.text)
        self.assertIn("no official filing, report or release was inspected", result.text)
        self.assertNotIn("at most CONFIRMED", result.text)


if __name__ == "__main__":
    unittest.main()
