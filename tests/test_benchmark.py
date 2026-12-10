import io
import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from math import sqrt
from types import SimpleNamespace

import numpy as np

import matplotlib.dates as mdates

from portfolio_analyzer.analytics.benchmark import (
    BenchmarkChartData,
    PerformanceSeries,
    calculate_benchmark_comparison,
)
from portfolio_analyzer.app import _render_charts
from portfolio_analyzer.charts import (
    ChartDataError,
    benchmark_caption,
    build_benchmark_figure,
    render_benchmark_chart,
)
from portfolio_analyzer.dates import format_date_fi, format_period_fi
from portfolio_analyzer.analytics.metrics import PortfolioAnalyticsError, calculate_valuation
from portfolio_analyzer.data.benchmarks import (
    BENCHMARKS,
    PERIOD_DAYS,
    BenchmarkError,
    normalize_period,
    resolve_benchmark,
)
from portfolio_analyzer.data.market_data import (
    FXRateBar,
    FXRateHistory,
    MarketDataUnavailable,
    PriceBar,
    PriceHistory,
)
from portfolio_analyzer.data.portfolio import parse_portfolio_csv
from portfolio_analyzer.data.symbols import resolve_yahoo_symbols
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.tools.risk_tools import make_risk_tools

from fakes import CSV, DAYS, make_data

D1, D2, D3, D4 = (date(2025, 1, d) for d in (2, 3, 4, 5))
FETCHED = datetime(2025, 1, 6, tzinfo=timezone.utc)


def history(symbol, rows):
    """rows: (date, close, adjusted_close)"""
    return PriceHistory(symbol, tuple(PriceBar(d, c, a) for d, c, a in rows), "test", FETCHED)


def flat(symbol, days, price):
    return history(symbol, [(d, price, price) for d in days])


def portfolio_of(*lines):
    header = "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
    return parse_portfolio_csv(io.StringIO(header + "\n".join(lines) + "\n"))


def compare(portfolio, histories, fx, benchmark, *, currency="EUR", benchmark_fx=None,
            period_days=2, latest_fx=None):
    valuation = calculate_valuation(
        portfolio, histories, latest_fx or {"EUR": 1}, base_currency="EUR"
    )
    return calculate_benchmark_comparison(
        portfolio, valuation, histories, fx, benchmark, currency, benchmark_fx,
        period_days=period_days,
    )


class BenchmarkRegistryTests(unittest.TestCase):
    def test_resolves_key_name_or_ticker_case_insensitively(self) -> None:
        for text in ("sp500", "S&P 500", "spy", " SPY "):
            with self.subTest(text):
                self.assertEqual(resolve_benchmark(text).key, "sp500")
        self.assertEqual(resolve_benchmark("^omxh25").key, "omxh25")

    def test_unknown_benchmark_lists_the_supported_ones(self) -> None:
        with self.assertRaisesRegex(BenchmarkError, "sp500.*nasdaq100.*msci_world.*msci_europe.*omxh25"):
            resolve_benchmark("dax")

    def test_period_aliases_and_rejection(self) -> None:
        self.assertEqual(
            [normalize_period(p) for p in ("1m", "3 months", "6mo", "1 year", "5y")],
            ["1mo", "3mo", "6mo", "1y", "5y"],
        )
        self.assertEqual(set(PERIOD_DAYS), {"1mo", "3mo", "6mo", "1y", "5y"})
        with self.assertRaises(BenchmarkError):
            normalize_period("2y")

    def test_index_tickers_are_flagged_as_price_only_and_etfs_as_total_return(self) -> None:
        self.assertFalse(BENCHMARKS["omxh25"].total_return)
        self.assertTrue(BENCHMARKS["omx_helsinki_gi"].total_return)
        for key in ("sp500", "nasdaq100", "msci_world", "msci_europe"):
            self.assertTrue(BENCHMARKS[key].total_return, key)
        self.assertEqual(BENCHMARKS["sp500"].currency, "USD")
        self.assertEqual(BENCHMARKS["msci_europe"].currency, "EUR")


class BenchmarkComparisonTests(unittest.TestCase):
    def test_converts_a_foreign_holding_to_base_currency_with_dated_fx(self) -> None:
        portfolio = portfolio_of("AAA,NASDAQ,1,100,USD")
        histories = {("AAA", "NASDAQ"): flat("AAA", (D1, D2, D3), 100.0)}
        usd_eur = {D1: 1.0, D2: 1.1, D3: 1.21}  # USD gains 10% twice against EUR

        result = compare(
            portfolio, histories, {"USD": usd_eur}, flat("BMK", (D1, D2, D3), 50.0),
            latest_fx={"EUR": 1, "USD": 1.21},
        )

        # Flat in USD, +21% in EUR; the flat EUR benchmark returns 0.
        self.assertAlmostEqual(result.portfolio.cumulative_return_percent, 21.0, places=8)
        self.assertAlmostEqual(result.benchmark.cumulative_return_percent, 0.0, places=8)
        self.assertAlmostEqual(result.relative_return_percentage_points, 21.0, places=8)
        self.assertEqual(result.base_currency, "EUR")

    def test_converts_a_foreign_benchmark_with_its_own_dated_fx(self) -> None:
        portfolio = portfolio_of("AAA,NASDAQ,1,100,USD")
        histories = {("AAA", "NASDAQ"): flat("AAA", (D1, D2, D3), 100.0)}
        usd_eur = {D1: 1.0, D2: 1.1, D3: 1.21}

        result = compare(
            portfolio, histories, {"USD": usd_eur}, flat("SPY", (D1, D2, D3), 400.0),
            currency="USD", benchmark_fx=usd_eur, latest_fx={"EUR": 1, "USD": 1.21},
        )

        self.assertAlmostEqual(result.benchmark.cumulative_return_percent, 21.0, places=8)
        self.assertAlmostEqual(result.relative_return_percentage_points, 0.0, places=8)

    def test_carries_the_previous_fx_rate_over_a_short_fx_gap_and_says_so(self) -> None:
        portfolio = portfolio_of("AAA,NASDAQ,1,100,USD")
        histories = {("AAA", "NASDAQ"): flat("AAA", (D1, D2, D3), 100.0)}
        usd_eur = {D1: 1.0, D3: 1.2}  # no quote on D2 (e.g. an FX holiday)

        result = compare(
            portfolio, histories, {"USD": usd_eur}, flat("BMK", (D1, D2, D3), 50.0),
            latest_fx={"EUR": 1, "USD": 1.2},
        )

        # D2 uses D1's rate (1.0): EUR values 100, 100, 120.
        self.assertEqual(result.observations, 2)
        self.assertAlmostEqual(result.portfolio.cumulative_return_percent, 20.0, places=8)
        self.assertTrue(any("most recent earlier rate" in w and "AAA 1" in w for w in result.warnings))

    def test_never_uses_a_later_fx_rate_to_fill_an_earlier_date(self) -> None:
        portfolio = portfolio_of("AAA,NASDAQ,1,100,USD")
        histories = {("AAA", "NASDAQ"): flat("AAA", (D1, D2, D3), 100.0)}

        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing dated FX rate for USD on 2025-01-02"):
            compare(
                portfolio, histories, {"USD": {D2: 1.0, D3: 1.0}}, flat("BMK", (D1, D2, D3), 50.0),
                latest_fx={"EUR": 1, "USD": 1.0},
            )

    def test_uses_only_dates_shared_by_every_holding_and_the_benchmark(self) -> None:
        portfolio = portfolio_of("AAA,NYSE,1,100,EUR", "BBB,HEL,1,100,EUR")
        histories = {
            ("AAA", "NYSE"): history("AAA", [(D1, 100, 100), (D2, 100, 100), (D3, 100, 100), (D4, 110, 110)]),
            ("BBB", "HEL"): history("BBB", [(D1, 100, 100), (D2, 100, 100), (D4, 120, 120)]),  # no D3
        }
        benchmark = history("BMK", [(D1, 100, 100), (D3, 100, 100), (D4, 105, 105)])  # no D2

        result = compare(portfolio, histories, {}, benchmark)

        # Only D1 and D4 are shared; the return is measured between them.
        self.assertEqual((result.start_date, result.end_date), (D1, D4))
        self.assertEqual(result.observations, 1)
        weight_a, weight_b = 110 / 230, 120 / 230  # latest-close market values
        self.assertAlmostEqual(
            result.portfolio.cumulative_return_percent,
            (weight_a * 0.10 + weight_b * 0.20) * 100,
            places=8,
        )
        self.assertAlmostEqual(result.benchmark.cumulative_return_percent, 5.0, places=8)
        self.assertTrue(any("left out" in w for w in result.warnings))
        self.assertTrue(any("Only 1 return" in w for w in result.warnings))
        self.assertIsNone(result.portfolio.annualized_volatility_percent)

    def test_uses_dividend_adjusted_prices_not_raw_closes(self) -> None:
        portfolio = portfolio_of("AAA,NYSE,1,100,EUR")
        # The raw close never moves; the adjusted close carries reinvested dividends.
        histories = {("AAA", "NYSE"): history("AAA", [(D1, 100, 100), (D2, 100, 105), (D3, 100, 110)])}
        benchmark = history("ETF", [(D1, 50, 50), (D2, 50, 52.5), (D3, 50, 55.125)])

        result = compare(portfolio, histories, {}, benchmark)

        self.assertAlmostEqual(result.portfolio.cumulative_return_percent, 10.0, places=8)
        self.assertAlmostEqual(result.benchmark.cumulative_return_percent, 10.25, places=8)
        self.assertAlmostEqual(result.relative_return_percentage_points, -0.25, places=8)

    def test_volatility_and_drawdown_use_the_shared_period_returns(self) -> None:
        portfolio = portfolio_of("AAA,NYSE,1,100,EUR")
        histories = {("AAA", "NYSE"): flat("AAA", (D1, D2, D3), 100.0)}
        benchmark = history("BMK", [(D1, 100, 100), (D2, 110, 110), (D3, 99, 99)])

        result = compare(portfolio, histories, {}, benchmark)

        self.assertAlmostEqual(result.benchmark.maximum_drawdown_percent, -10.0, places=8)
        self.assertAlmostEqual(
            result.benchmark.annualized_volatility_percent,
            float(np.std([0.1, -0.1], ddof=1)) * sqrt(252) * 100,
            places=8,
        )
        self.assertAlmostEqual(result.portfolio.maximum_drawdown_percent, 0.0, places=8)
        self.assertAlmostEqual(result.portfolio.annualized_volatility_percent, 0.0, places=8)

    def test_warns_when_the_shared_history_is_shorter_than_the_requested_period(self) -> None:
        portfolio = portfolio_of("AAA,NYSE,1,100,EUR")
        histories = {("AAA", "NYSE"): flat("AAA", (D1, D2, D3), 100.0)}

        result = compare(portfolio, histories, {}, flat("BMK", (D1, D2, D3), 10.0), period_days=365)

        self.assertTrue(any("shorter history" in w for w in result.warnings))

    def test_incomplete_data_is_an_error_not_a_guess(self) -> None:
        portfolio = portfolio_of("AAA,NYSE,1,100,EUR")
        histories = {("AAA", "NYSE"): flat("AAA", (D1, D2, D3), 100.0)}
        stale_usd = {D1: 1.0}
        far_day = date(2025, 1, 20)
        far_portfolio_histories = {("AAA", "NYSE"): flat("AAA", (D1, D2, far_day), 100.0)}
        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing dated FX rate for USD"):
            # The only earlier rate is 18 days old, beyond the 5-day carry-forward limit.
            compare(portfolio, far_portfolio_histories, {},
                    flat("SPY", (D1, D2, far_day), 1.0), currency="USD", benchmark_fx=stale_usd)

        cases = {
            "Missing adjusted close": (history("BMK", [(D1, 1, 1), (D2, 1, None), (D3, 1, 1)]), "EUR", None),
            "Missing dated FX rate for USD": (flat("SPY", (D1, D2, D3), 1.0), "USD", None),
            "is empty": (history("BMK", []), "EUR", None),
            "Fewer than two dates": (flat("BMK", (date(2024, 12, 1), date(2024, 12, 2)), 1.0), "EUR", None),
        }
        for message, (benchmark, currency, fx) in cases.items():
            with self.subTest(message), self.assertRaisesRegex(PortfolioAnalyticsError, message):
                compare(portfolio, histories, {}, benchmark, currency=currency, benchmark_fx=fx)

    def test_missing_holding_history_or_fx_is_an_error(self) -> None:
        portfolio = portfolio_of("AAA,NASDAQ,1,100,USD")
        histories = {("AAA", "NASDAQ"): flat("AAA", (D1, D2, D3), 100.0)}
        valuation = calculate_valuation(
            portfolio, histories, {"EUR": 1, "USD": 1}, base_currency="EUR"
        )
        benchmark = flat("BMK", (D1, D2, D3), 10.0)

        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing dated FX rate"):
            calculate_benchmark_comparison(
                portfolio, valuation, histories, {}, benchmark, "EUR", None, period_days=2
            )
        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing price history"):
            calculate_benchmark_comparison(
                portfolio, valuation, {}, {}, benchmark, "EUR", None, period_days=2
            )


class FinnishDateTests(unittest.TestCase):
    def test_formats_day_month_year_with_zero_padding(self) -> None:
        self.assertEqual(format_date_fi(date(2026, 6, 10)), "10.06.2026")
        self.assertEqual(format_date_fi(date(2026, 1, 5)), "05.01.2026")

    def test_period_uses_an_en_dash_between_exact_dates(self) -> None:
        self.assertEqual(
            format_period_fi(date(2026, 6, 10), date(2026, 12, 10)), "10.06.2026\u201310.12.2026"
        )

    def test_dates_are_formatted_for_display_only(self) -> None:
        d = date(2026, 6, 10)
        self.assertEqual(d.isoformat(), "2026-06-10")  # internal value stays a date
        self.assertEqual(format_date_fi(d), "10.06.2026")


def chart_data(dates=(D1, D2, D3), total_return=True, **overrides):
    n = len(dates)
    values = dict(
        dates=tuple(dates),
        portfolio_index=tuple(100.0 + i for i in range(n)),
        benchmark_index=tuple(100.0 - i for i in range(n)),
        portfolio_drawdown_percent=tuple(0.0 for _ in range(n)),
        benchmark_drawdown_percent=tuple(-float(i) for i in range(n)),
    )
    values.update(overrides)
    return BenchmarkChartData(
        benchmark_name="S&P 500", benchmark_symbol="SPY", total_return=total_return,
        period="3mo", base_currency="EUR", series=PerformanceSeries(**values),
    )


class PerformanceSeriesTests(unittest.TestCase):
    def test_series_is_rebased_to_100_with_drawdowns_and_one_row_per_shared_date(self) -> None:
        portfolio = portfolio_of("AAA,NYSE,1,100,EUR")
        histories = {("AAA", "NYSE"): flat("AAA", (D1, D2, D3), 100.0)}
        benchmark = history("BMK", [(D1, 100, 100), (D2, 110, 110), (D3, 99, 99)])

        result = compare(portfolio, histories, {}, benchmark)

        series = result.series
        self.assertEqual(series.dates, (D1, D2, D3))
        self.assertEqual(result.trading_days, 3)
        self.assertEqual(result.trading_days, result.observations + 1)
        self.assertEqual(series.portfolio_index, (100.0, 100.0, 100.0))
        for actual, expected in zip(series.benchmark_index, (100.0, 110.0, 99.0)):
            self.assertAlmostEqual(actual, expected, places=8)
        self.assertAlmostEqual(series.benchmark_drawdown_percent[-1], -10.0, places=8)
        self.assertAlmostEqual(
            min(series.benchmark_drawdown_percent), result.benchmark.maximum_drawdown_percent, places=8
        )
        self.assertAlmostEqual(
            series.benchmark_index[-1] / 100 - 1, result.benchmark.cumulative_return_percent / 100, places=8
        )

    def test_series_only_covers_dates_shared_with_the_benchmark(self) -> None:
        portfolio = portfolio_of("AAA,NYSE,1,100,EUR")
        histories = {("AAA", "NYSE"): flat("AAA", (D1, D2, D3, D4), 100.0)}

        result = compare(portfolio, histories, {}, flat("BMK", (D1, D3, D4), 10.0))

        self.assertEqual(result.series.dates, (D1, D3, D4))


class BenchmarkChartTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name)

    def tearDown(self) -> None:
        self.dir.cleanup()

    def test_writes_a_png_named_by_benchmark_period_and_iso_end_date(self) -> None:
        file = render_benchmark_chart(chart_data(), self.path / "nested")

        self.assertEqual(file.path.name, "benchmark_SPY_3mo_2025-01-04.png")
        self.assertTrue(file.path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(file.path.stat().st_size, 5000)

    def test_caption_has_exact_finnish_dates_and_trading_days(self) -> None:
        file = render_benchmark_chart(chart_data(), self.path)

        self.assertEqual(
            file.caption, "S&P 500 (SPY), 02.01.2025\u201304.01.2025, 3 trading days, EUR"
        )
        self.assertEqual(file.caption, benchmark_caption(chart_data()))

    def test_has_a_performance_chart_and_a_separate_drawdown_chart(self) -> None:
        figure = build_benchmark_figure(chart_data())

        performance, drawdown = figure.axes
        self.assertIn("Rebased to 100", performance.get_ylabel())
        self.assertIn("Drawdown", drawdown.get_ylabel())
        self.assertEqual(len(performance.get_lines()) >= 2, True)
        first_series = performance.get_lines()[0].get_ydata()
        self.assertEqual(list(first_series), [100.0, 101.0, 102.0])  # rebased to 100
        self.assertLessEqual(max(max(line.get_ydata()) for line in drawdown.get_lines()[:2]), 0)

    def test_axes_use_the_finnish_date_format(self) -> None:
        figure = build_benchmark_figure(chart_data())

        formatter = figure.axes[1].xaxis.get_major_formatter()
        self.assertEqual(formatter(mdates.date2num(date(2026, 6, 10))), "10.06.2026")

    def test_states_the_estimate_caveat_and_flags_price_only_benchmarks(self) -> None:
        def texts(total_return):
            return " ".join(t.get_text() for t in build_benchmark_figure(chart_data(total_return=total_return)).texts)

        self.assertIn("not actual historical performance", texts(True))
        self.assertNotIn("excludes dividends", texts(True))
        self.assertIn("excludes dividends", texts(False))

    def test_refuses_to_draw_with_too_little_or_inconsistent_history(self) -> None:
        one_day = chart_data(dates=(D1,))
        with self.assertRaisesRegex(ChartDataError, "at least two dates"):
            render_benchmark_chart(one_day, self.path)
        with self.assertRaisesRegex(ChartDataError, "different lengths"):
            render_benchmark_chart(chart_data(benchmark_index=(100.0, 99.0)), self.path)
        self.assertEqual(list(self.path.glob("*.png")), [])  # nothing half-written

    def test_app_reports_a_chart_failure_instead_of_raising(self) -> None:
        charts, errors = _render_charts([chart_data(dates=(D1,))], self.path)

        self.assertEqual(charts, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("S&P 500", errors[0])

    def test_app_draws_one_chart_per_benchmark_and_period(self) -> None:
        charts, errors = _render_charts([chart_data(), chart_data(), chart_data(total_return=False)], self.path)

        self.assertEqual((len(charts), errors), (1, []))

    def test_unwritable_directory_is_reported_not_raised(self) -> None:
        blocker = self.path / "file"
        blocker.write_text("x")

        charts, errors = _render_charts([chart_data()], blocker / "sub")

        self.assertEqual(charts, [])
        self.assertEqual(len(errors), 1)


def context():
    portfolio = parse_portfolio_csv(io.StringIO(CSV))
    return SimpleNamespace(
        state=st.initial_state(portfolio, resolve_yahoo_symbols(portfolio), "EUR")
    )


def benchmark_tool(data):
    return next(t for t in make_risk_tools(data) if t.__name__ == "compare_to_benchmark")


class BenchmarkToolTests(unittest.TestCase):
    def test_reports_estimate_period_and_calculated_metrics(self) -> None:
        data, prices, *_ = make_data()

        result = benchmark_tool(data)("sp500", "3mo", context())

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["base_currency"], "EUR")
        self.assertEqual(result["benchmark"]["yahoo_symbol"], "SPY")
        self.assertIn("total return", result["benchmark"]["return_basis"])
        self.assertIn("ESTIMATE", result["note"])
        self.assertIn("CURRENT holdings", result["methodology"])
        self.assertEqual(result["requested_period"], "3mo")
        period = result["comparison_period"]
        self.assertEqual((period["start"], period["end"]), (DAYS[0].isoformat(), DAYS[-1].isoformat()))
        self.assertEqual(period["return_observations"], len(DAYS) - 1)
        self.assertEqual(result["warnings"], [])
        for side in ("portfolio_estimate", "benchmark_result"):
            self.assertEqual(
                set(result[side]),
                {"cumulative_return_percent", "annualized_volatility_percent", "maximum_drawdown_percent"},
            )
        self.assertAlmostEqual(
            result["relative_return_percentage_points"],
            result["portfolio_estimate"]["cumulative_return_percent"]
            - result["benchmark_result"]["cumulative_return_percent"],
            delta=0.02,
        )

        # The USD benchmark is converted to EUR with the same dated FX rates.
        usd_eur = {bar.date: bar.rate for bar in prices.get_fx_rate_history("USD", "EUR").bars}
        spy = dict(zip(DAYS, prices._data["SPY"]))
        in_eur = [spy[d] * usd_eur[d] for d in DAYS]
        self.assertAlmostEqual(
            result["benchmark_result"]["cumulative_return_percent"],
            (in_eur[-1] / in_eur[0] - 1) * 100,
            delta=0.01,
        )

    def test_period_is_given_as_exact_finnish_dates_with_the_real_trading_day_count(self) -> None:
        data, *_ = make_data()

        result = benchmark_tool(data)("sp500", "3mo", context())

        period = result["comparison_period"]
        self.assertEqual(period["display"], "01.06.2025\u201328.09.2025")
        self.assertEqual(period["trading_days"], len(DAYS))
        self.assertEqual(period["trading_days"], period["return_observations"] + 1)
        self.assertEqual((period["start"], period["end"]), ("2025-06-01", "2025-09-28"))  # ISO kept

    def test_trading_days_reflect_dates_actually_shared_not_the_requested_period(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def gappy(symbol, **kwargs):
            full = original(symbol, **kwargs)
            if symbol != "SPY":
                return full
            return PriceHistory(symbol, tuple(b for i, b in enumerate(full.bars) if i % 3), "fake", full.fetched_at)

        prices.get_price_history = gappy
        result = benchmark_tool(data)("sp500", "6mo", context())

        self.assertEqual(result["comparison_period"]["trading_days"], 80)

    def test_daily_series_is_queued_for_the_app_and_not_returned_to_the_model(self) -> None:
        data, *_ = make_data()
        ctx = context()

        result = benchmark_tool(data)("sp500", "3mo", ctx)

        self.assertNotIn("series", result)
        self.assertLess(len(json.dumps(result)), 6000)
        queued = data.take_chart_data(ctx.state[st.CONVERSATION_ID])
        self.assertEqual(len(queued), 1)
        self.assertEqual(len(queued[0].series.dates), len(DAYS))
        self.assertEqual(queued[0].series.portfolio_index[0], 100.0)
        self.assertAlmostEqual(
            queued[0].series.portfolio_index[-1] / 100 - 1,
            result["portfolio_estimate"]["cumulative_return_percent"] / 100,
            delta=0.0002,
        )
        self.assertEqual(data.take_chart_data(ctx.state[st.CONVERSATION_ID]), [])  # handed over once

    def test_no_chart_is_queued_when_the_comparison_fails(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def one_day(symbol, **kwargs):
            full = original(symbol, **kwargs)
            return PriceHistory(symbol, full.bars[:1], "fake", full.fetched_at) if symbol == "SPY" else full

        prices.get_price_history = one_day
        ctx = context()
        result = benchmark_tool(data)("sp500", "3mo", ctx)

        self.assertEqual(result["status"], "error")
        self.assertIn("Fewer than two dates", result["message"])
        self.assertEqual(data.take_chart_data(ctx.state[st.CONVERSATION_ID]), [])

    def test_benchmark_with_no_overlapping_dates_is_an_error(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def elsewhere(symbol, **kwargs):
            full = original(symbol, **kwargs)
            if symbol != "IMEU.AS":  # EUR benchmark: no FX lookup before the overlap check
                return full
            bars = tuple(PriceBar(date(2020, 1, 1 + i), b.close, b.adjusted_close) for i, b in enumerate(full.bars[:5]))
            return PriceHistory(symbol, bars, "fake", full.fetched_at)

        prices.get_price_history = elsewhere
        result = benchmark_tool(data)("msci_europe", "3mo", context())

        self.assertEqual(result["status"], "error")
        self.assertIn("Fewer than two dates", result["message"])

    def test_eur_benchmark_needs_no_fx_but_usd_benchmark_does(self) -> None:
        data, prices, *_ = make_data()
        benchmark_tool(data)("msci_europe", "6mo", context())
        self.assertEqual(set(prices.calls), {"AAA", "BBB.ST", "CCC.HE", "USDEUR", "SEKEUR", "IMEU.AS"})

        data, prices, *_ = make_data()
        benchmark_tool(data)("S&P 500", "6mo", context())
        self.assertEqual(prices.calls.count("USDEUR"), 2)  # holdings + benchmark

    def test_price_only_benchmark_warns_that_dividends_are_excluded(self) -> None:
        data, *_ = make_data()
        tool = benchmark_tool(data)

        price_only = tool("omxh25", "6mo", context())
        total = tool("omx_helsinki_gi", "6mo", context())

        self.assertIn("price return only", price_only["benchmark"]["return_basis"])
        self.assertTrue(any("excludes dividends" in w for w in price_only["warnings"]))
        self.assertIn("total return", total["benchmark"]["return_basis"])
        self.assertFalse(any("excludes dividends" in w for w in total["warnings"]))

    def test_short_history_for_the_requested_period_is_warned_about(self) -> None:
        data, *_ = make_data()

        result = benchmark_tool(data)("sp500", "1y", context())

        self.assertTrue(any("shorter history" in w for w in result["warnings"]))

    def test_missing_benchmark_dates_are_reported_not_filled(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def gappy(symbol, **kwargs):
            full = original(symbol, **kwargs)
            if symbol != "SPY":
                return full
            return PriceHistory(
                symbol, tuple(b for i, b in enumerate(full.bars) if i % 3), "fake", full.fetched_at
            )

        prices.get_price_history = gappy
        result = benchmark_tool(data)("sp500", "6mo", context())

        self.assertEqual(result["status"], "ok")
        # 120 bars minus every third (indices 0, 3, ...) leaves 80 shared dates.
        self.assertEqual(result["comparison_period"]["return_observations"], 79)
        self.assertTrue(any("left out" in w for w in result["warnings"]))

    def test_rejects_unknown_benchmark_and_period(self) -> None:
        data, *_ = make_data()
        tool = benchmark_tool(data)

        unknown = tool("dax", "1y", context())
        bad_period = tool("sp500", "2y", context())

        self.assertEqual(unknown["status"], "error")
        self.assertIn("Unknown benchmark", unknown["message"])
        self.assertEqual(bad_period["status"], "error")
        self.assertIn("Unsupported period", bad_period["message"])

    def test_unavailable_benchmark_or_fx_data_is_an_error(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def failing(symbol, **kwargs):
            if symbol == "SPY":
                raise MarketDataUnavailable("no SPY prices")
            return original(symbol, **kwargs)

        prices.get_price_history = failing
        result = benchmark_tool(data)("sp500", "1y", context())
        self.assertEqual(result["status"], "error")
        self.assertIn("S&P 500", result["message"])
        self.assertIn("no SPY prices", result["message"])
        self.assertNotIn("portfolio_estimate", result)

    def test_unavailable_holding_data_is_an_error(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def failing(symbol, **kwargs):
            if symbol == "AAA":
                raise MarketDataUnavailable("no AAA prices")
            return original(symbol, **kwargs)

        prices.get_price_history = failing
        result = benchmark_tool(data)("sp500", "1y", context())
        self.assertEqual(result["status"], "error")
        self.assertIn("AAA", result["message"])

    def test_each_period_is_fetched_with_that_period_and_cached_separately(self) -> None:
        data, prices, *_ = make_data()
        periods: list[tuple[str, str]] = []
        original = prices.get_price_history

        def recording(symbol, *, period="1y", interval="1d"):
            periods.append((symbol, period))
            return original(symbol, period=period, interval=interval)

        prices.get_price_history = recording
        tool = benchmark_tool(data)
        ctx = context()

        tool("sp500", "1mo", ctx)
        self.assertEqual({p for _, p in periods}, {"1mo"})
        self.assertIn(("SPY", "1mo"), periods)

        calls = len(prices.calls)
        again = tool("sp500", "1mo", ctx)
        self.assertEqual(len(prices.calls), calls)
        self.assertEqual(again["data_retrieval"]["portfolio_prices"]["retrieval"], "cache")
        self.assertEqual(again["data_retrieval"]["benchmark_prices"]["retrieval"], "cache")

        five_years = tool("sp500", "5y", ctx)
        self.assertEqual(five_years["data_retrieval"]["portfolio_prices"]["retrieval"], "fresh")
        self.assertIn(("AAA", "5y"), periods)

    def test_default_period_snapshot_is_shared_with_the_risk_tools(self) -> None:
        data, *_ = make_data()
        ctx = context()
        risk = next(t for t in make_risk_tools(data) if t.__name__ == "get_portfolio_risk")
        risk("", ctx)

        result = benchmark_tool(data)("sp500", "1y", ctx)  # "1y" is the service default

        self.assertEqual(result["data_retrieval"]["portfolio_prices"]["retrieval"], "cache")


if __name__ == "__main__":
    unittest.main()
