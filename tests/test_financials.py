import asyncio
import unittest
from datetime import date, datetime, timezone

from portfolio_analyzer.analytics.financials import analyze_financials, comparison_table, format_amount
from portfolio_analyzer.data.financial_statements import CompanyStatements
from portfolio_analyzer.data.research import (
    Page, ResearchError, SearchHit, Source, Passage, assess_evidence, classify_source, extract_html,
    gather_evidence, mentions, parse_date, registered_domain, select_passages, serialize_evidence,
)
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.tools.financial_tools import make_financial_tools, name_matches

from fakes import NOW, FakeFundamentals, FakeResearch, FakeStatements, make_data
from test_tools import context, tool

TODAY = date(2025, 12, 1)


def analysis(symbol="AAA", statements=None, fundamentals=None):
    fundamentals = fundamentals or FakeFundamentals().get_company_fundamentals(symbol)
    statements = statements or FakeStatements().get_company_statements(symbol)
    return analyze_financials(fundamentals, statements, today=TODAY)


def figures(result):
    return {f.name: f for group in result.groups.values() for f in group}


class MetricTests(unittest.TestCase):
    def test_growth_margins_and_cash_flow_are_calculated_in_python(self) -> None:
        f = figures(analysis())
        self.assertAlmostEqual(f["revenue_growth_fy"].value, 400 / 364 - 1)
        self.assertAlmostEqual(f["operating_margin_fy"].value, 0.25)
        self.assertAlmostEqual(f["net_margin_fy"].value, 0.20)
        self.assertAlmostEqual(f["free_cash_flow_fy"].value, 80.0)  # OCF 120 - capex 40
        self.assertAlmostEqual(f["net_debt"].value, 40.0)  # debt 100 - cash 60

    def test_every_figure_names_its_period(self) -> None:
        f = figures(analysis())
        self.assertIn("2024", f["operating_margin_fy"].basis)
        self.assertIn("2025-09-30", f["operating_margin_ttm"].basis)

    def test_format_amount_uses_iso_codes_not_symbols(self) -> None:
        self.assertEqual(format_amount(176_200_000_000, "SEK"), "SEK 176.2B")
        self.assertNotIn("$", format_amount(5_000_000, "DKK"))
        self.assertIn("currency not reported", format_amount(5_000_000, None))

    def test_missing_statements_leave_figures_unavailable_not_invented(self) -> None:
        empty = CompanyStatements("AAA", {}, {}, "fake", NOW)
        result = analysis(statements=empty)
        self.assertNotIn("revenue_growth_fy", figures(result))
        self.assertIn("ttm_unavailable", {f.code for f in result.flags})

    def test_ttm_is_not_built_across_a_missing_quarter(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        quarterly = {k: {d: v for d, v in rows.items() if d != date(2025, 6, 30)} for k, rows in statements.quarterly.items()}
        result = analysis(statements=CompanyStatements("AAA", statements.annual, quarterly, "fake", NOW))
        self.assertNotIn("operating_margin_ttm", figures(result))
        self.assertIn("ttm_unavailable", {f.code for f in result.flags})

    def test_currency_mismatch_skips_price_based_valuation(self) -> None:
        fundamentals = FakeFundamentals().get_company_fundamentals("AAA")
        from dataclasses import replace
        result = analysis(fundamentals=replace(fundamentals, financial_currency="SEK"))
        self.assertIn("currency_mismatch", {f.code for f in result.flags})
        self.assertNotIn("price_to_sales_ttm", figures(result))

    def test_inconsistent_headline_figure_is_flagged_not_silently_used(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        annual = {**statements.annual, "Net Income": {date(2024, 12, 31): 800.0, date(2023, 12, 31): 72.0}}
        result = analysis(statements=CompanyStatements("AAA", annual, statements.quarterly, "fake", NOW))
        self.assertTrue({"net_income_mismatch", "unusually_high_margin"} & {f.code for f in result.flags})

    def test_revenue_basis_mismatch_suppresses_ratios(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        annual = {**statements.annual, "Total Revenue": {date(2024, 12, 31): 4000.0, date(2023, 12, 31): 3640.0}}
        result = analysis(statements=CompanyStatements("AAA", annual, statements.quarterly, "fake", NOW))
        self.assertIn("revenue_basis_mismatch", {f.code for f in result.flags})
        self.assertNotIn("operating_margin_fy", figures(result))

    def test_negative_fcf_despite_profit_creates_a_development_to_research(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        annual = statements.annual  # fiscal-year FCF is positive (120 - 40)
        quarterly = {**statements.quarterly, "Capital Expenditure": {d: -90.0 for d in statements.quarterly["Total Revenue"]}}
        result = analysis(statements=CompanyStatements("AAA", annual, quarterly, "fake", NOW))
        self.assertIn("negative_fcf_despite_profit", {f.code for f in result.flags})
        self.assertTrue(result.developments)
        self.assertTrue(all(d.candidate_causes for d in result.developments))

    def test_stale_data_is_flagged(self) -> None:
        result = analyze_financials(
            FakeFundamentals().get_company_fundamentals("AAA"),
            FakeStatements().get_company_statements("AAA"), today=date(2026, 12, 1),
        )
        self.assertIn("stale_data", {f.code for f in result.flags})

    def test_banks_get_bank_metrics_and_note_unavailable_ones(self) -> None:
        from dataclasses import replace
        bank = replace(FakeFundamentals().get_company_fundamentals("AAA"), sector="Financial Services")
        statements = FakeStatements().get_company_statements("AAA")
        annual = {**statements.annual, "Net Interest Income": {date(2024, 12, 31): 50.0, date(2023, 12, 31): 40.0}}
        result = analysis(fundamentals=bank, statements=CompanyStatements("AAA", annual, statements.quarterly, "fake", NOW))
        self.assertEqual(result.profile, "financial")
        self.assertIn("cet1_ratio", result.unavailable)
        self.assertNotIn("net_debt_to_ebitda_ttm", figures(result))

    def test_comparison_table_holds_ratios_with_periods(self) -> None:
        table = comparison_table([analysis("AAA"), analysis("PEER")])
        row = next(r for r in table["rows"] if r["metric"] == "operating_margin_ttm")
        self.assertEqual(set(row["values"]), {"AAA", "PEER"})
        self.assertIn("2025-09-30", row["values"]["AAA"]["basis"])


class FinancialAnalysisToolTests(unittest.TestCase):
    def run_tool(self, data, name, *args):
        result = tool(make_financial_tools(data), name)(*args, context())
        return asyncio.run(result) if asyncio.iscoroutine(result) else result

    def test_summary_is_shorter_than_detailed_and_detailed_has_history(self) -> None:
        data = make_data()[0]
        summary = self.run_tool(data, "get_financial_analysis", ["AAA"], "summary")["companies"][0]
        detailed = self.run_tool(data, "get_financial_analysis", ["AAA"], "detailed")["companies"][0]
        count = lambda c: sum(len(v) for v in c["figures"].values())
        self.assertLess(count(summary), count(detailed))
        self.assertNotIn("history", summary)
        self.assertIn("history", detailed)
        names = {f["name"] for fs in summary["figures"].values() for f in fs}
        self.assertTrue({
            "operating_cash_flow_ttm",
            "capital_expenditure_fy",
            "capex_to_revenue_ttm",
            "net_income_growth_latest_quarter_yoy",
            "roe_fy",
        } <= names)

    def test_detailed_results_are_saved_for_the_final_summary_table(self) -> None:
        ctx = context()

        result = tool(make_financial_tools(make_data()[0]), "get_financial_analysis")(
            [], "detailed", ctx
        )

        self.assertEqual(ctx.state[st.DETAILED_FINANCIAL_RESULTS], result)

    def test_failed_statements_are_reported_not_replaced(self) -> None:
        statements = FakeStatements()
        statements.unavailable.add("BBB.ST")
        data, *_ = make_data(statements_provider=statements)
        result = self.run_tool(data, "get_financial_analysis", [], "summary")
        self.assertEqual([f["symbol"] for f in result["failed"]], ["BBB.ST"])
        self.assertNotIn("BBB.ST", {c["provider_symbol"] for c in result["companies"]})

    def test_non_holdings_are_refused(self) -> None:
        result = self.run_tool(make_data()[0], "get_financial_analysis", ["PEER"], "summary")
        self.assertEqual(result["status"], "error")

    def test_wrong_ticker_for_the_named_company_is_rejected(self) -> None:
        peers = [{"ticker": "PEER", "name": "Totally Different Corp", "relationship": "direct", "rationale": "x"}]
        result = self.run_tool(make_data()[0], "compare_companies", "AAA", peers)
        self.assertEqual(result["peer_assessments"], [])
        self.assertIn("wrong ticker", result["rejected_candidates"][0]["reason"])

    def test_name_matching_ignores_legal_suffixes(self) -> None:
        self.assertTrue(name_matches("Novo Nordisk A/S", "Novo Nordisk A/S"))
        self.assertTrue(name_matches("Alphabet Inc.", "Alphabet Inc. Class A"))
        self.assertFalse(name_matches("Pfizer Inc", "Merck & Co., Inc."))


HTML = """<html><head><title>Q3 report</title><meta property="article:published_time" content="2025-10-29T10:00:00Z"></head>
<body><script>var x=1</script><p>Capital expenditures increased due to investments in data centers and technical infrastructure.</p>
<p>The weather was nice.</p></body></html>"""
CAPEX = "Acme: Capital expenditures increased due to investments in data centers and technical infrastructure. " * 2


class ResearchTests(unittest.TestCase):
    def test_html_extraction_drops_scripts_and_reads_title_and_date(self) -> None:
        title, text, published = extract_html(HTML)
        self.assertEqual(title, "Q3 report")
        self.assertNotIn("var x", text)
        self.assertEqual(published, date(2025, 10, 29))

    def test_parse_date_returns_none_for_garbage(self) -> None:
        self.assertIsNone(parse_date("soon"))
        self.assertIsNone(parse_date(None))

    def test_sources_are_ranked_by_official_status(self) -> None:
        self.assertEqual(classify_source("https://www.sec.gov/x", "10-K", "acme.com")[0], 1)
        self.assertEqual(classify_source("https://abc.xyz/investor/q3-interim-report.pdf", "Interim report", "abc.xyz")[0], 1)
        self.assertEqual(classify_source("https://investor.acme.com/news", "Press release", "acme.com")[0], 2)
        self.assertEqual(classify_source("https://www.globenewswire.com/x", "Results", "acme.com")[0], 2)
        self.assertEqual(classify_source("https://blog.example.org/acme", "Acme analysis", "acme.com")[0], 3)
        self.assertEqual(registered_domain("https://www.acme.com/about"), "acme.com")

    def test_lookalike_domain_is_not_treated_as_official(self) -> None:
        self.assertEqual(classify_source("https://acme.com.evil.net/annual-report", "Annual report", "acme.com")[0], 3)

    def test_passages_prefer_relevant_text_and_cause_mentions(self) -> None:
        found = select_passages("Unrelated paragraph.\n" + CAPEX + "\nAnother unrelated.", "capital expenditures", ["data centers"])
        self.assertTrue(found)
        self.assertIn("data centers", found[0][0])
        self.assertTrue(mentions(found[0][0], "data center"))

    def source(self, tier, text, explanatory=True):
        s = Source("S1", "https://x.test/a", "T", tier, "k", None, NOW)
        s.passages = [Passage("S1.1", text, explanatory, [])]
        return s

    def test_official_explanatory_source_is_supported_and_cause_is_tested(self) -> None:
        result = assess_evidence([self.source(1, CAPEX)], ["data centers", "acquisition"])
        self.assertEqual(result["strength"], "supported")
        self.assertEqual(result["cause_support"]["data centers"]["status"], "mentioned_in_sources")
        self.assertEqual(result["cause_support"]["acquisition"]["status"], "not_found_in_retrieved_sources")

    def test_news_only_evidence_is_limited_and_no_sources_is_none(self) -> None:
        self.assertEqual(assess_evidence([self.source(3, CAPEX)], [])["strength"], "limited")
        self.assertEqual(assess_evidence([], ["x"])["strength"], "none")

    def gather(self, client):
        return gather_evidence(client, company="Acme", domain="acme.com", topic="capital expenditures",
                               causes=["data centers"], period="Q3 2025")

    def test_gather_fetches_real_pages_and_cites_them(self) -> None:
        url = "https://investor.acme.com/q3-earnings-release"
        page = Page(url, "Q3 earnings", CAPEX, date(2025, 10, 29), NOW)
        evidence = self.gather(FakeResearch([SearchHit("Q3 earnings", url)], {url: page}))
        out = serialize_evidence(evidence, ["data centers"])
        self.assertEqual([s["url"] for s in out["sources"]], [url])
        self.assertIn(url, out["sources"][0]["citation"])
        self.assertEqual(out["evidence_assessment"]["strength"], "supported")

    def test_failed_search_and_unfetchable_pages_give_no_evidence_not_made_up_sources(self) -> None:
        evidence = self.gather(FakeResearch(search_error=ResearchError("down")))
        out = serialize_evidence(evidence, ["data centers"])
        self.assertEqual(out["sources"], [])
        self.assertTrue(out["search_failures"])
        self.assertEqual(out["evidence_assessment"]["strength"], "none")
        evidence = self.gather(FakeResearch([SearchHit("x", "https://news.test/1")]))
        out = serialize_evidence(evidence, [])
        self.assertEqual(out["sources"], [])
        self.assertEqual(out["unusable_sources"][0]["url"], "https://news.test/1")

    def test_irrelevant_page_is_not_cited(self) -> None:
        url = "https://news.test/weather"
        page = Page(url, "Weather", "It rained all day in the city and people stayed inside. " * 5, None, NOW)
        out = serialize_evidence(self.gather(FakeResearch([SearchHit("w", url)], {url: page})), [])
        self.assertEqual(out["sources"], [])


class ResearchToolTests(unittest.TestCase):
    def research(self, client, symbol="AAA", causes=("data centers",)):
        data, *_ = make_data(research_client=client)
        ctx = context()
        result = asyncio.run(tool(make_financial_tools(data), "research_financial_development")(
            symbol, "capital expenditures", list(causes), ctx))
        return result, ctx.state

    def test_retrieved_sources_are_recorded_so_citations_can_be_checked(self) -> None:
        url = "https://www.aaa.com/investors/q3-earnings-release"
        page = Page(url, "Q3 earnings", CAPEX, date(2025, 10, 29), NOW)
        result, state = self.research(FakeResearch([SearchHit("Q3", url)], {url: page}))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["period_searched"], "Q3 2025")
        self.assertEqual(st.unverified_links(f"See {url} and https://made-up.example/x", state), ["https://made-up.example/x"])

    def test_no_evidence_says_the_cause_cannot_be_verified(self) -> None:
        result, state = self.research(FakeResearch())
        self.assertEqual(result["status"], "no_evidence_found")
        self.assertIn("could not be verified", result["guidance"])
        self.assertEqual(result["sources"], [])

    def test_only_holdings_can_be_researched(self) -> None:
        result, _ = self.research(FakeResearch(), symbol="PEER")
        self.assertEqual(result["status"], "error")


class UnverifiedLinkTests(unittest.TestCase):
    def test_news_and_research_links_are_known_and_others_are_not(self) -> None:
        state = {}
        st.record_sources(state, st.NEWS_SOURCES, ["https://news.example/a"])
        st.record_sources(state, st.RESEARCH_SOURCES, ["https://www.sec.gov/f"])
        text = "[a](https://news.example/a), https://www.sec.gov/f. And https://fake.example/z)."
        self.assertEqual(st.unverified_links(text, state), ["https://fake.example/z"])


if __name__ == "__main__":
    unittest.main()


class ExplanationLabelTests(unittest.TestCase):
    def source(self, tier, text, explanatory=True):
        s = Source("S1", "https://x.test/a", "T", tier, "k", None, NOW)
        s.passages = [Passage("S1.1", text, explanatory, [])]
        return s

    def labels(self, sources, causes):
        support = assess_evidence(sources, causes)["cause_support"]
        return {c: v["max_supported_label"] for c, v in support.items()}

    def test_confirmed_plausible_and_unconfirmed_ceilings(self) -> None:
        official = self.source(1, "Capex rose because of investments in data centers.")
        news = self.source(3, "Analysts expect more spending on AI infrastructure.")
        labels = self.labels([official, news], ["data centers", "AI infrastructure", "acquisitions"])
        self.assertEqual(labels, {"data centers": "confirmed", "AI infrastructure": "plausible", "acquisitions": "unconfirmed"})

    def test_news_only_mention_cannot_be_confirmed(self) -> None:
        self.assertEqual(self.labels([self.source(3, "data centers drive capex")], ["data centers"]), {"data centers": "plausible"})

    def test_official_mention_without_explanatory_language_is_only_plausible(self) -> None:
        self.assertEqual(self.labels([self.source(1, "data centers list", explanatory=False)], ["data centers"]), {"data centers": "plausible"})

    def test_nothing_retrieved_means_unconfirmed(self) -> None:
        self.assertEqual(self.labels([], ["data centers"]), {"data centers": "unconfirmed"})


class NewDevelopmentTests(unittest.TestCase):
    def codes(self, **changes):
        statements = FakeStatements().get_company_statements("AAA")
        return {d.code for d in analysis(statements=CompanyStatements(
            "AAA", changes.get("annual", statements.annual), changes.get("quarterly", statements.quarterly), "fake", NOW)).developments}

    def test_net_income_decline_is_flagged_for_research(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        annual = {**statements.annual, "Net Income": {date(2024, 12, 31): 50.0, date(2023, 12, 31): 80.0}}
        self.assertIn("net_income_decline", self.codes(annual=annual))

    def test_capex_heavy_relative_to_operating_cash_flow_is_flagged(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        quarterly = {**statements.quarterly, "Capital Expenditure": {d: -22.0 for d in statements.quarterly["Total Revenue"]}}
        self.assertTrue({"capex_high_relative_to_operating_cash_flow", "capital_expenditure_surge"} & self.codes(quarterly=quarterly))

    def test_low_and_high_pe_are_flagged_but_not_called_cheap(self) -> None:
        from dataclasses import replace
        from decimal import Decimal
        base = FakeFundamentals().get_company_fundamentals("AAA")  # P/E 13
        for pe, code in ((Decimal("9"), "low_valuation"), (Decimal("55"), "high_valuation")):
            metrics = {**base.metrics, "trailing_pe": replace(base.metrics["trailing_pe"], value=pe)}
            result = analysis(fundamentals=replace(base, metrics=metrics))
            dev = next(d for d in result.developments if d.code == code)
            self.assertNotIn("undervalued", dev.summary.lower())
        self.assertNotIn("low_valuation", {d.code for d in analysis().developments})


class NonOperatingAndHistoryTests(unittest.TestCase):
    def gains(self):
        statements = FakeStatements().get_company_statements("AAA")
        quarterly = {
            **statements.quarterly,
            "Other Income Expense": {d: 15.0 for d in statements.quarterly["Total Revenue"]},
            "Pretax Income": {d: 40.0 for d in statements.quarterly["Total Revenue"]},
            "Tax Provision": {d: 8.0 for d in statements.quarterly["Total Revenue"]},
            "Gain On Sale Of Security": {d: 12.0 for d in statements.quarterly["Total Revenue"]},
        }
        from dataclasses import replace
        from decimal import Decimal
        from portfolio_analyzer.data.fundamentals import FundamentalMetric
        base = FakeFundamentals().get_company_fundamentals("AAA")
        cap = FundamentalMetric("market_cap", Decimal("1000"), "currency", "USD", "current", None, "marketCap")
        fundamentals = replace(base, metrics={**base.metrics, "market_cap": cap})
        return analysis(fundamentals=fundamentals, statements=CompanyStatements("AAA", statements.annual, quarterly, "fake", NOW))

    def test_non_operating_breakdown_and_adjusted_pe(self) -> None:
        result = self.gains()
        self.assertEqual(result.non_operating["share_of_pretax_income"], "38%")
        self.assertIn("does not say", result.non_operating["composition_note"])
        self.assertIn("trailing_pe_excluding_non_operating_approx", figures(result))

    def test_no_adjusted_pe_without_material_gains(self) -> None:
        result = analysis()
        self.assertIsNone(result.non_operating)
        self.assertNotIn("trailing_pe_excluding_non_operating_approx", figures(result))

    def test_history_table_labels_periods_and_leaves_gaps_empty(self) -> None:
        table = analysis().history_table
        self.assertEqual(table["columns"], ["FY 2023-12-31", "FY 2024-12-31", "TTM 2025-09-30"])
        fcf = next(r for r in table["rows"] if r["metric"] == "free_cash_flow")["values"]
        self.assertIsNone(fcf["FY 2023-12-31"])  # Yahoo gave no 2023 cash flow
        self.assertEqual(fcf["FY 2024-12-31"], "USD 80")
        self.assertTrue(any("nothing is estimated" in n for n in table["notes"]))

    def test_history_table_is_absent_without_annual_data_and_skips_inconsistent_revenue(self) -> None:
        self.assertIsNone(analysis(statements=CompanyStatements("AAA", {}, {}, "fake", NOW)).history_table)
        statements = FakeStatements().get_company_statements("AAA")
        annual = {**statements.annual, "Total Revenue": {date(2024, 12, 31): 4000.0, date(2023, 12, 31): 3640.0}}
        table = analysis(statements=CompanyStatements("AAA", annual, statements.quarterly, "fake", NOW)).history_table
        revenue = next((r for r in table["rows"] if r["metric"] == "revenue"), None)
        self.assertTrue(revenue is None or all(v is None for k, v in revenue["values"].items() if k.startswith("FY")))


class SourceRelevanceTests(unittest.TestCase):
    def test_page_about_another_company_is_not_cited(self) -> None:
        url = "https://www.sec.gov/Archives/edgar/data/1/etsy-10q.htm"
        text = "Capital expenditures increased due to investments in data centers and infrastructure. " * 3
        client = FakeResearch([SearchHit("Etsy 10-Q", url)], {url: Page(url, "Etsy 10-Q", text, None, NOW)})
        evidence = gather_evidence(client, company="Essity AB", domain="essity.com", topic="capital expenditures",
                                   causes=["data centers"], period="Q3 2025")
        self.assertEqual(evidence.sources, [])
        self.assertIn("does not mention the company", evidence.failed[0]["reason"])

    def test_citation_names_the_publisher_and_date(self) -> None:
        source = Source("S1", "https://www.essity.com/r", "Year-end report", 1, "company annual/interim report", date(2026, 1, 22), NOW)
        self.assertIn("essity.com", source.citation)
        self.assertIn("2026-01-22", source.citation)
        self.assertIn("(https://www.essity.com/r)", source.citation)


class ConsistencyAndTransparencyTests(unittest.TestCase):
    def run_tool(self, data, name, *args):
        return tool(make_financial_tools(data), name)(*args, context())

    def test_summary_and_detailed_use_identical_figures_and_periods(self) -> None:
        data = make_data()[0]
        summary = self.run_tool(data, "get_financial_analysis", ["AAA"], "summary")["companies"][0]
        detailed = self.run_tool(data, "get_financial_analysis", ["AAA"], "detailed")["companies"][0]
        flat = lambda c: {f["name"]: (f["display"], f["basis"]) for fs in c["figures"].values() for f in fs}  # noqa: E731
        detail_figures = flat(detailed)
        for name, value in flat(summary).items():
            self.assertEqual(detail_figures[name], value)
        self.assertEqual(summary["periods"], detailed["periods"])
        self.assertEqual(summary["reporting_currency"], detailed["reporting_currency"])

    def test_period_alignment_flags_missing_or_different_periods_and_currencies(self) -> None:
        from dataclasses import replace
        from portfolio_analyzer.analytics.financials import period_alignment
        same = [analysis("AAA"), analysis("PEER")]
        self.assertTrue(period_alignment(same)["comparable"])
        statements = FakeStatements().get_company_statements("PEER")
        later = {k: {d.replace(year=d.year + 1): v for d, v in rows.items()} for k, rows in statements.quarterly.items()}
        shifted = analyze_financials(FakeFundamentals().get_company_fundamentals("PEER"),
                                     CompanyStatements("PEER", statements.annual, later, "fake", NOW), today=date(2027, 1, 1))
        self.assertFalse(period_alignment([analysis("AAA"), shifted])["comparable"])
        no_ttm = analysis("PEER", statements=CompanyStatements("PEER", statements.annual, {}, "fake", NOW))
        self.assertIn("No trailing-12-month figures", " ".join(period_alignment([analysis("AAA"), no_ttm])["notes"]))
        sek = replace(FakeFundamentals().get_company_fundamentals("PEER"), financial_currency="SEK")
        self.assertIn("currencies differ", " ".join(period_alignment([analysis("AAA"), analysis("PEER", fundamentals=sek)])["notes"]))

    def test_multi_company_tool_output_carries_period_alignment(self) -> None:
        result = self.run_tool(make_data()[0], "get_financial_analysis", [], "summary")
        self.assertIn("comparable", result["period_alignment"])

    def test_adjusted_pe_explains_what_was_adjusted_and_is_labelled_approximate(self) -> None:
        result = NonOperatingAndHistoryTests().gains()
        method = result.non_operating["adjusted_pe_method"]
        self.assertIn("APPROXIMATION", method)
        self.assertIn("non-operating income", method)
        self.assertIn("tax rate", method)
        self.assertEqual(result.non_operating["reported_trailing_pe"], "13.0x")
        self.assertIn("approximation", figures(result)["trailing_pe_excluding_non_operating_approx"].note)

    def test_net_margin_far_below_operating_margin_is_investigated(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        quarterly = {**statements.quarterly, "Net Income": {d: 8.0 for d in statements.quarterly["Total Revenue"]}}
        result = analysis(statements=CompanyStatements("AAA", statements.annual, quarterly, "fake", NOW))
        self.assertIn("net_margin_far_below_operating_margin", {d.code for d in result.developments})

    def test_net_income_decline_names_the_fiscal_year_to_search(self) -> None:
        statements = FakeStatements().get_company_statements("AAA")
        annual = {**statements.annual, "Net Income": {date(2024, 12, 31): 40.0, date(2023, 12, 31): 80.0}}
        dev = next(d for d in analysis(statements=CompanyStatements("AAA", annual, statements.quarterly, "fake", NOW)).developments
                   if d.code == "net_income_decline")
        self.assertEqual(dev.research_period, "full year 2024")


class StrictConfirmationTests(unittest.TestCase):
    def label(self, text, cause="impairment", topic="net income decline", tier=1):
        source = Source("S1", "https://x.test/a", "T", tier, "k", None, NOW)
        source.passages = [Passage("S1.1", text, True, [cause])]
        return assess_evidence([source], [cause], topic)["cause_support"][cause]["max_supported_label"]

    def test_explicit_link_between_cause_and_the_change_is_confirmed(self) -> None:
        self.assertEqual(self.label("Net income decreased due to an impairment of SEK 2.1 billion."), "confirmed")

    def test_accounting_policy_or_uncertainty_note_is_only_plausible(self) -> None:
        text = "Climate-related matters increased uncertainty in impairment testing of goodwill, affecting net income estimates."
        self.assertEqual(self.label(text), "plausible")

    def test_forward_looking_or_hedged_statements_are_not_confirmation(self) -> None:
        self.assertEqual(self.label("Net income may decrease due to an impairment next year."), "plausible")
        self.assertEqual(self.label("We expect net income to fall because of an impairment."), "plausible")

    def test_a_mention_without_a_causal_connector_is_only_plausible(self) -> None:
        self.assertEqual(self.label("The group completed an impairment review. Net income decline was discussed."), "plausible")

    def test_cause_and_connector_must_share_a_sentence(self) -> None:
        self.assertEqual(self.label("Impairment was recorded. Net income fell due to weaker volumes."), "plausible")

    def test_passage_about_a_different_measure_cannot_confirm_this_topic(self) -> None:
        self.assertEqual(self.label("Net sales decreased due to currency effects.", cause="currency effects", topic="net income decline"), "plausible")

    def test_news_is_never_confirmed_even_with_a_clear_sentence(self) -> None:
        self.assertEqual(self.label("Net income decreased due to an impairment.", tier=3), "plausible")


class CitationTitleTests(unittest.TestCase):
    def test_scraped_widget_text_is_removed_from_the_title(self) -> None:
        source = Source("S1", "https://www.fool.com/x", "Call Transcript | The Motley FoolArrow downArrow downArrow up", 2, "k", None, NOW)
        self.assertNotIn("Arrow", source.citation)
        self.assertIn("Motley Fool", source.citation)
