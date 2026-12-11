"""Offline tests for the research pipeline optimization, deduplication, budgets,
timeouts, error handling, recovery, FY/TTM summary reconciliation, and timing."""

import asyncio
import http.client
import threading
import time
import unittest
import urllib.error
from datetime import date
from types import SimpleNamespace
from unittest import mock

from portfolio_analyzer.agents import common, financial, manager
from portfolio_analyzer.app import _detailed_company_summaries
from portfolio_analyzer.data import research
from portfolio_analyzer.data.research import (
    Page,
    PermanentResearchError,
    SearchHit,
    TransientResearchError,
    TurnResearchBudget,
    WebClient,
    gather_evidence,
    normalize_period,
    topics_overlap,
    validate_and_normalize_url,
)
from portfolio_analyzer.timing import TimingCollector
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.tools.financial_tools import make_financial_tools

from fakes import NOW, make_data
from test_tools import context, tool


class CountingResearchClient:
    """Thread-safe fake research client that counts every search & fetch call."""

    def __init__(
        self,
        hits_by_keyword: dict[str, list[SearchHit]],
        pages: dict[str, Page | Exception],
        delays: dict[str, float] | None = None,
    ) -> None:
        self._hits_by_keyword = hits_by_keyword
        self._pages = pages
        self._delays = delays or {}
        self._lock = threading.Lock()
        self.search_calls: list[str] = []
        self.fetch_calls: list[str] = []

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        deadline: float | None = None,
        retry_counter: list[int] | None = None,
    ) -> list[SearchHit]:
        with self._lock:
            self.search_calls.append(query)
        lowered = query.lower()
        for keyword, hits in self._hits_by_keyword.items():
            if keyword in lowered:
                return list(hits)
        return []

    def fetch(
        self,
        url: str,
        *,
        deadline: float | None = None,
        retry_counter: list[int] | None = None,
    ) -> Page:
        with self._lock:
            self.fetch_calls.append(url)
        delay = self._delays.get(url, 0.0)
        if delay > 0:
            time.sleep(delay)
        result = self._pages.get(url)
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise PermanentResearchError(f"HTTP 404 for {url}")
        return result


def _page(url: str, title: str, text: str, published_at: date | None = date(2026, 2, 6)) -> Page:
    return Page(url=url, title=title, text=text, published_at=published_at, fetched_at=NOW)


class UrlValidationAndRetryTests(unittest.TestCase):
    def test_validate_and_normalize_url_handles_spaces_unicode_and_rejects_malformed(self) -> None:
        clean, err = validate_and_normalize_url("https://ir.aboutamazon.com/reports/Annual Report 2025.pdf")
        self.assertIsNone(err)
        self.assertEqual(clean, "https://ir.aboutamazon.com/reports/Annual%20Report%202025.pdf")

        # Control characters, bad port, bad scheme, search redirects, binary files rejected cleanly
        for bad in (
            "",
            "https://example.com/bad\npath",
            "https://example.com:notaport/doc",
            "ftp://example.com/report.pdf",
            "https://www.bing.com/aclick?ld=abc",
            "https://example.com/archive.zip",
        ):
            normalized, reason = validate_and_normalize_url(bad)
            self.assertIsNone(normalized, f"Expected rejection for {bad!r}")
            self.assertIsNotNone(reason)

    def test_permanent_errors_are_not_retried(self) -> None:
        cases = [
            ("403", urllib.error.HTTPError("https://ir.example.com/10k.htm", 403, "Forbidden", {}, None)),
            ("404", urllib.error.HTTPError("https://ir.example.com/10k.htm", 404, "Not Found", {}, None)),
            ("InvalidURL", http.client.InvalidURL("URL can't contain control characters")),
        ]
        for label, exc in cases:
            with self.subTest(case=label):
                attempts = 0

                def opener(request, timeout=None):
                    nonlocal attempts
                    attempts += 1
                    raise exc

                retries = [0]
                with mock.patch.object(research, "_is_public_host", return_value=True), \
                        mock.patch("urllib.request.urlopen", opener):
                    with self.assertRaises(PermanentResearchError):
                        WebClient().fetch("https://ir.example.com/10k.htm", retry_counter=retries)
                self.assertEqual(attempts, 1, f"Permanent error {label} must not be retried")
                self.assertEqual(retries[0], 0)

    def test_malformed_url_rejected_before_network_and_does_not_crash_gather(self) -> None:
        valid_url = "https://ir.aboutamazon.com/sec-filings/10-k-2025.htm"
        bad_url = "https://ir.aboutamazon.com/bad\nurl"
        valid_page = _page(
            valid_url,
            "Amazon 2025 Form 10-K",
            (
                "Amazon.com, Inc. capital expenditures increased to $131.8 billion in 2025 primarily reflecting "
                "investments in technology infrastructure for AWS and artificial intelligence services, reducing free cash flow."
            ),
        )
        client = CountingResearchClient(
            {"amazon": [SearchHit("Bad", bad_url), SearchHit("Amazon 10-K", valid_url)]},
            {valid_url: valid_page},
        )
        ev = gather_evidence(
            client,
            company="Amazon.com, Inc.",
            domain="amazon.com",
            topic="capital expenditure surge and free cash flow decline",
            causes=["AWS infrastructure capex"],
            period="full year 2025",
        )
        self.assertEqual(len(ev.sources), 1)
        self.assertEqual(ev.sources[0].url, valid_url)
        self.assertNotIn(bad_url, client.fetch_calls)
        self.assertGreaterEqual(ev.stats.get("urls_rejected", 0), 1)

    def test_transient_errors_receive_bounded_retry_and_recover(self) -> None:
        attempts = 0

        class OkResponse:
            headers = {"Content-Type": "text/html; charset=utf-8"}

            def read(self, limit: int = -1) -> bytes:
                return b"<html><title>Report</title><p>Amazon capital expenditures rose due to AWS.</p></html>"

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return None

        def flaky_opener(request, timeout=None):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise urllib.error.HTTPError(request.full_url, 503, "Service Unavailable", {}, None)
            return OkResponse()

        retries = [0]
        with mock.patch.object(research, "_is_public_host", return_value=True), \
                mock.patch("urllib.request.urlopen", flaky_opener), \
                mock.patch("time.sleep", return_value=None):
            page = WebClient().fetch("https://ir.aboutamazon.com/10k.htm", retry_counter=retries)
        self.assertEqual(attempts, 2)
        self.assertEqual(retries[0], 1)
        self.assertIn("Amazon capital expenditures", page.text)

    def test_persistent_transient_error_stops_after_bounded_retries(self) -> None:
        attempts = 0

        def always_timeout(request, timeout=None):
            nonlocal attempts
            attempts += 1
            raise TimeoutError("timed out")

        retries = [0]
        with mock.patch.object(research, "_is_public_host", return_value=True), \
                mock.patch("urllib.request.urlopen", always_timeout), \
                mock.patch("time.sleep", return_value=None):
            with self.assertRaises(TransientResearchError):
                WebClient().fetch("https://ir.aboutamazon.com/10k.htm", retry_counter=retries)
        self.assertEqual(attempts, 2)
        self.assertEqual(retries[0], 1)


class DeduplicationReuseAndCacheSeparationTests(unittest.TestCase):
    def test_topics_overlap_matches_similar_wordings_and_keeps_distinct_topics_separate(self) -> None:
        self.assertTrue(
            topics_overlap(
                "capital expenditure surge and free cash flow decline",
                ["AWS capex", "free cash flow"],
                "why CapEx increased and FCF dropped",
                ["capital expenditures", "free cash flow decline"],
            )
        )
        self.assertTrue(
            topics_overlap(
                "Trainium 3 impact on AWS operating margins",
                ["Trainium 3", "AWS margins"],
                "AWS margin impact of Trainium3 custom chips",
                ["Trainium3", "AWS operating margin"],
            )
        )
        self.assertFalse(
            topics_overlap(
                "capital expenditure surge and free cash flow decline",
                ["AWS capex"],
                "Trainium 3 impact on AWS operating margins",
                ["Trainium 3", "custom silicon"],
            )
        )

    def test_amazon_style_overlapping_requests_dedup_and_reuse_corpus(self) -> None:
        """Amazon-style scenario: model requests CapEx/FCF twice and Trainium3/AWS margins twice."""
        url_10k = "https://www.sec.gov/Archives/edgar/data/1018724/aaa-10-k-2025.htm"
        page_10k = _page(
            url_10k,
            "AAA Inc 2025 Form 10-K",
            (
                "AAA Inc purchases of property and equipment (capital expenditures) rose sharply to $131.8 billion in 2025 "
                "to support AWS infrastructure expansion and artificial intelligence demand, which reduced free cash flow.\n\n"
                "AAA Inc also deployed custom silicon including Trainium 3 accelerators in AWS data centers; "
                "AWS operating margins expanded primarily driven by Trainium 3 infrastructure efficiencies."
            ),
        )
        client = CountingResearchClient(
            {"aaa": [SearchHit("AAA Inc 2025 10-K", url_10k)]},
            {url_10k: page_10k},
        )
        data, *_ = make_data(research_client=client)
        tools = make_financial_tools(data)
        research_fn = tool(tools, "research_financial_development")
        ctx = context()

        # 1. First CapEx / FCF call performs search + fetch
        r1 = asyncio.run(
            research_fn(
                "AAA",
                "capital expenditure surge and free cash flow decline",
                ["AWS infrastructure capex", "free cash flow"],
                ctx,
                period="full year 2025",
            )
        )
        searches_after_1 = len(client.search_calls)
        fetches_after_1 = len(client.fetch_calls)
        self.assertEqual(r1["status"], "ok")
        self.assertGreater(searches_after_1, 0)
        self.assertEqual(fetches_after_1, 1)

        # 2. Nearly identical CapEx / FCF wording -> deduplicated, 0 new searches or fetches
        r2 = asyncio.run(
            research_fn(
                "AAA",
                "why CapEx increased and FCF dropped",
                ["capital expenditures", "free cash flow decline"],
                ctx,
                period="FY 2025",
            )
        )
        self.assertEqual(r2["status"], "ok")
        self.assertTrue(r2["reused_from_cache"])
        self.assertEqual(len(client.search_calls), searches_after_1)
        self.assertEqual(len(client.fetch_calls), fetches_after_1)

        # 3. Distinct topic (Trainium 3 / AWS margins) -> reuses already-fetched 10-K document without re-fetching!
        r3 = asyncio.run(
            research_fn(
                "AAA",
                "Trainium 3 impact on AWS operating margins",
                ["Trainium 3", "AWS operating margin"],
                ctx,
                period="full year 2025",
            )
        )
        self.assertEqual(r3["status"], "ok")
        self.assertTrue(r3["reused_from_cache"])
        self.assertEqual(len(client.fetch_calls), fetches_after_1)
        self.assertIn("Trainium 3", r3["sources"][0]["passages"][0]["text"])

        # 4. Overlapping Trainium 3 call -> deduplicated again, still 1 total fetch across 4 calls
        r4 = asyncio.run(
            research_fn(
                "AAA",
                "AWS margin impact of Trainium 3 chips",
                ["Trainium 3"],
                ctx,
                period="2025",
            )
        )
        self.assertEqual(r4["status"], "ok")
        self.assertTrue(r4["reused_from_cache"])
        self.assertEqual(len(client.fetch_calls), 1)
        self.assertEqual(len(client.search_calls), searches_after_1)

    def test_cache_keys_separate_companies_and_reporting_periods(self) -> None:
        url_aaa_2025 = "https://www.sec.gov/Archives/edgar/data/1/aaa-10-k-2025.htm"
        url_aaa_2024 = "https://www.sec.gov/Archives/edgar/data/1/aaa-10-k-2024.htm"
        url_bbb_2025 = "https://www.sec.gov/Archives/edgar/data/2/bbb-10-k-2025.htm"
        pages = {
            url_aaa_2025: _page(
                url_aaa_2025,
                "AAA Inc 2025 10-K",
                "AAA Inc 2025 capital expenditure surged to $90 billion driven by cloud infrastructure expansion and higher capex in 2025.",
            ),
            url_aaa_2024: _page(
                url_aaa_2024,
                "AAA Inc 2024 10-K",
                "AAA Inc 2024 capital expenditure rose moderately in 2024 due to regional fulfillment capex investments.",
            ),
            url_bbb_2025: _page(
                url_bbb_2025,
                "BBB.ST Inc 2025 10-K",
                "BBB.ST Inc 2025 capital expenditure surged in 2025 driven by cloud servers and European capex expansion.",
            ),
        }
        client = CountingResearchClient(
            {
                "aaa inc 2025": [SearchHit("AAA 2025", url_aaa_2025)],
                "aaa inc 2024": [SearchHit("AAA 2024", url_aaa_2024)],
                "bbb": [SearchHit("BBB 2025", url_bbb_2025)],
                "aaa": [SearchHit("AAA 2025", url_aaa_2025), SearchHit("AAA 2024", url_aaa_2024)],
            },
            pages,
        )
        data, *_ = make_data(research_client=client)
        research_fn = tool(make_financial_tools(data), "research_financial_development")
        ctx = context()

        r_a25 = asyncio.run(research_fn("AAA", "capital expenditure surge", ["capex"], ctx, period="full year 2025"))
        r_a24 = asyncio.run(research_fn("AAA", "capital expenditure surge", ["capex"], ctx, period="full year 2024"))
        r_b25 = asyncio.run(research_fn("BBB", "capital expenditure surge", ["capex"], ctx, period="full year 2025"))

        self.assertFalse(r_a25.get("reused_from_cache", False))
        self.assertFalse(r_a24.get("reused_from_cache", False))
        self.assertFalse(r_b25.get("reused_from_cache", False))
        self.assertNotEqual(normalize_period("full year 2025"), normalize_period("full year 2024"))
        self.assertTrue(any("bbb" in s["url"] for s in r_b25["sources"]))
        self.assertTrue(all("bbb" not in s["url"] for s in r_a25["sources"]))


class BudgetAndTimeoutTests(unittest.TestCase):
    def test_budget_exhaustion_returns_explicit_unverified_status(self) -> None:
        # Distinct topics with no matching corpus text so each consumes 1 topic slot.
        client = CountingResearchClient({}, {})
        data, *_ = make_data(research_client=client)
        data.configure_research_budget(max_topics_per_company=2, max_cumulative_seconds=110.0)
        research_fn = tool(make_financial_tools(data), "research_financial_development")
        ctx = context()

        r1 = asyncio.run(research_fn("AAA", "capital expenditure", ["capex"], ctx, period="full year 2025"))
        r2 = asyncio.run(research_fn("AAA", "advertising revenue", ["ads"], ctx, period="full year 2025"))
        searches_before_3 = len(client.search_calls)
        r3 = asyncio.run(research_fn("AAA", "prime video licensing", ["content"], ctx, period="full year 2025"))

        self.assertEqual(r1["status"], "no_evidence_found")
        self.assertEqual(r2["status"], "no_evidence_found")
        self.assertEqual(r3["status"], "budget_exhausted")
        self.assertTrue(r3.get("budget_limit_reached"))
        self.assertEqual(len(client.search_calls), searches_before_3)
        self.assertEqual(r3["evidence_assessment"]["cause_support"]["content"]["max_supported_label"], "unconfirmed")
        self.assertEqual(r3["evidence_assessment"]["cause_support"]["content"]["evidence_label"], "UNVERIFIED HYPOTHESIS")
        self.assertIn("never disproven", r3["guidance"].lower())
        # Logged in research section with transparent budget-cap note
        section = st.research_section("", ctx.state, 0)
        self.assertIn("research budget reached", section.lower())
        self.assertIn("not disproven", section.lower())

    def test_cumulative_time_budget_stops_new_research(self) -> None:
        budget = TurnResearchBudget(max_topics_per_company=3, max_cumulative_seconds=10.0, per_task_seconds=50.0)
        task_budget, reason = budget.remaining_for_task("AAA")
        self.assertEqual(task_budget, 10.0)
        self.assertIsNone(reason)
        budget.record_elapsed(9.5)
        task_budget2, reason2 = budget.remaining_for_task("BBB")
        self.assertIsNone(task_budget2)
        self.assertIn("cumulative research time budget", (reason2 or "").lower())

    def test_per_task_timeout_preserves_partial_results_and_marks_uninspected(self) -> None:
        fast_url = "https://www.sec.gov/Archives/edgar/data/1/fast-10k-2025.htm"
        slow_url = "https://www.sec.gov/Archives/edgar/data/1/slow-supplement-2025.htm"
        fast_page = _page(
            fast_url,
            "AAA Inc 2025 10-K",
            "AAA Inc capital expenditures increased to $131.8 billion in 2025 driven by AWS infrastructure.",
        )
        slow_page = _page(
            slow_url,
            "AAA Inc 2025 Supplement",
            "AAA Inc supplemental capex breakdown.",
        )
        client = CountingResearchClient(
            {"aaa": [SearchHit("AAA 10-K", fast_url), SearchHit("AAA Supplement", slow_url)]},
            {fast_url: fast_page, slow_url: slow_page},
            delays={fast_url: 0.02, slow_url: 0.8},
        )
        data, *_ = make_data(research_client=client)
        data.configure_research_budget(max_topics_per_company=3, max_cumulative_seconds=60.0, per_task_seconds=0.25)
        research_fn = tool(make_financial_tools(data), "research_financial_development")
        ctx = context()

        t0 = time.perf_counter()
        result = asyncio.run(
            research_fn("AAA", "capital expenditure surge", ["AWS infrastructure"], ctx, period="full year 2025")
        )
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 0.7, "Task timeout must return promptly without waiting for slow fetch")
        self.assertEqual(result["status"], "partial_timeout")
        self.assertTrue(result["timed_out"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["url"], fast_url)
        self.assertTrue(
            any(p["url"] == slow_url for p in result["official_sources_not_inspected"]),
            "Unfinished official URL must be disclosed in official_sources_not_inspected",
        )
        self.assertIn("never disproven", result["guidance"].lower())


class RecoveryAccuracyAndTimingTests(unittest.TestCase):
    def test_model_failure_fallback_preserves_completed_research_and_forbids_full_restart(self) -> None:
        callback_ctx = SimpleNamespace(
            agent_name="financial_analyst",
            state={
                st.DETAILED_FINANCIAL_RESULTS: {"companies": [{"provider_symbol": "AMZN", "company_name": "Amazon.com, Inc."}]},
                st.RESEARCH_LOG: [{"company": "Amazon.com, Inc.", "symbol": "AMZN", "topic": "capex"}],
            },
        )
        response = common.model_failure_fallback(callback_ctx, None, TimeoutError("ReadTimeout after 150s"))
        text = response.content.parts[0].text
        self.assertIn("[financial_analyst could not complete:", text)
        self.assertIn("MODEL_FAILURE_RECOVERY", text)
        self.assertIn("Do NOT call refresh_market_data", text)
        self.assertIn("do NOT restart the full analysis", text)
        self.assertIn("Evidence check", text)

    def test_manager_and_financial_instructions_guard_against_contradiction_and_restarts(self) -> None:
        self.assertIn("MODEL_FAILURE_RECOVERY", manager.INSTRUCTION)
        self.assertIn("NEVER call refresh_market_data", manager.INSTRUCTION)
        self.assertIn("general investment mentions", manager.INSTRUCTION)
        self.assertIn("AI investment race", manager.INSTRUCTION)
        self.assertIn("FY", manager.INSTRUCTION)
        self.assertIn("TTM", manager.INSTRUCTION)

        self.assertIn("at most three DISTINCT topics", financial.INSTRUCTION)
        self.assertIn("budget_exhausted", financial.INSTRUCTION)
        self.assertIn("partial_timeout", financial.INSTRUCTION)
        self.assertIn("never classify uninvestigated or timed-out claims as disproven", financial.INSTRUCTION)
        self.assertIn("both FY and TTM", financial.INSTRUCTION)

    def test_detailed_company_summaries_shows_both_ttm_and_fy_fcf_when_they_differ(self) -> None:
        state = {
            st.DETAILED_FINANCIAL_RESULTS: {
                "companies": [
                    {
                        "provider_symbol": "NOVO-B.CO",
                        "company_name": "Novo Nordisk A/S",
                        "periods": {
                            "latest_fiscal_year_end": "2025-12-31",
                            "trailing_twelve_months_end": "2026-03-31",
                        },
                        "figures": {
                            "growth": [
                                {"name": "revenue_growth_yoy", "display": "+25.0%", "basis": "FY 2025"},
                            ],
                            "cash_flow": [
                                {"name": "free_cash_flow_ttm", "display": "DKK 45.0B", "basis": "TTM to 2026-03-31"},
                                {"name": "free_cash_flow_fy", "display": "DKK 29.0B", "basis": "FY 2025"},
                            ],
                        },
                    }
                ]
            }
        }
        table = _detailed_company_summaries(state)
        self.assertIn("DKK 45.0B (TTM to 2026-03-31)", table)
        self.assertIn("DKK 29.0B (FY 2025)", table)
        self.assertIn("TTM = trailing four quarters and FY = latest fiscal year cover different 12-month windows", table)

    def test_research_timing_instrumentation_records_detailed_breakdown(self) -> None:
        url = "https://www.sec.gov/Archives/edgar/data/1/aaa-10-k-2025.htm"
        page = _page(
            url,
            "AAA Inc 2025 Form 10-K",
            "AAA Inc capital expenditures surged to $131.8 billion in 2025 for AWS infrastructure.",
        )
        client = CountingResearchClient(
            {"aaa": [SearchHit("AAA 10-K", url)]},
            {url: page},
        )
        collector = TimingCollector(enabled=True)
        collector.begin_turn()
        data, *_ = make_data(research_client=client, timing=collector)
        research_fn = tool(make_financial_tools(data), "research_financial_development")
        ctx = context()

        asyncio.run(research_fn("AAA", "capital expenditure surge", ["AWS"], ctx, period="full year 2025"))
        asyncio.run(research_fn("AAA", "why CapEx increased", ["AWS"], ctx, period="FY 2025"))
        turn = collector.end_turn()

        self.assertEqual(len(turn.research_calls), 2)
        first, second = turn.research_calls
        self.assertEqual(first.status, "ok")
        self.assertEqual(first.docs_fetched, 1)
        self.assertEqual(first.docs_inspected, 1)
        self.assertGreater(first.search_queries, 0)
        self.assertEqual(second.status, "reused")
        self.assertTrue(second.topic_cache_hit)
        self.assertEqual(second.docs_fetched, 0)
        self.assertGreaterEqual(second.docs_reused, 1)

        report = turn.format_report()
        self.assertIn("research:", report)
        self.assertIn("status=ok", report)
        self.assertIn("status=reused", report)


if __name__ == "__main__":
    unittest.main()
