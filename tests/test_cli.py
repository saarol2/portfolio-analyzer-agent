import io
import tempfile
import unittest
from pathlib import Path

from rich.console import Console

from portfolio_analyzer.app import PortfolioChat
from portfolio_analyzer.cli import run_session, show_answer

from fakes import CSV, ScriptedLlm, make_data


class CliTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.csv = str(Path(self.dir.name) / "p.csv")
        Path(self.csv).write_text(CSV, encoding="utf-8")

    def tearDown(self) -> None:
        self.dir.cleanup()

    async def run_lines(self, lines, csv=None, trace=False, terminal=False):
        data, *_ = make_data()
        chat = PortfolioChat(
            model=ScriptedLlm(), data=data, chart_dir=Path(self.dir.name) / "charts"
        )
        feed, buffer = iter(lines), io.StringIO()
        console = Console(file=buffer, force_terminal=terminal, width=300, color_system=None)

        def read(_prompt):
            try:
                return next(feed)
            except StopIteration:
                raise EOFError from None

        code = await run_session(
            chat, csv or self.csv, base_currency="EUR", symbol_map=None, show_trace=trace,
            console=console, read=read,
        )
        return code, buffer.getvalue()

    async def test_question_then_exit(self) -> None:
        code, output = await self.run_lines(["What is the volatility of AAA?", "/exit"])
        self.assertEqual(code, 0)
        self.assertIn("Portfolio Manager answer", output)

    async def test_analyze_command_runs_comprehensive_analysis(self) -> None:
        _, output = await self.run_lines(["/analyze", "/exit"], trace=True)
        self.assertIn("portfolio_manager -> full_portfolio_analysis", output)
        self.assertIn("risk_analyst -> get_portfolio_risk", output)

    async def test_benchmark_chart_is_saved_and_its_exact_dates_are_shown(self) -> None:
        _, output = await self.run_lines(["compare with the benchmark", "/exit"])

        self.assertIn("Chart: S&P 500 (SPY), 01.06.2025–28.09.2025, 120 trading days, EUR", output)
        saved = list((Path(self.dir.name) / "charts").glob("*.png"))
        self.assertEqual([p.name for p in saved], ["benchmark_SPY_1y_2025-09-28.png"])
        self.assertIn(str(saved[0]), output.replace("\n", ""))

    async def test_no_chart_lines_for_ordinary_questions(self) -> None:
        _, output = await self.run_lines(["What is the volatility of AAA?", "/exit"])
        self.assertNotIn("Chart:", output)

    async def test_help_and_new_commands(self) -> None:
        _, output = await self.run_lines(["/help", "/new", "/exit"])
        self.assertIn("/analyze", output)
        self.assertIn("New conversation started", output)

    async def test_new_with_missing_file_keeps_current_conversation(self) -> None:
        _, output = await self.run_lines(["/new nope.csv", "/exit"])
        self.assertIn("Keeping the current conversation", output)

    async def test_bad_portfolio_path_exits_with_error(self) -> None:
        code, output = await self.run_lines([], csv="missing.csv")
        self.assertEqual(code, 2)
        self.assertIn("Could not load portfolio", output)

    async def test_piped_output_is_plain_text_without_escape_codes_or_panels(self) -> None:
        _, output = await self.run_lines(["What is the volatility of AAA?", "/exit"])
        self.assertNotIn("\x1b", output)
        self.assertNotIn("╭", output)
        self.assertIn("Portfolio Manager answer", output)

    async def test_piped_output_is_not_hard_wrapped(self) -> None:
        buffer = io.StringIO()
        console = Console(file=buffer, force_terminal=False, width=40)
        row = "| " + "x" * 30 + " | " + "y" * 30 + " |"

        show_answer(console, row)

        self.assertEqual(buffer.getvalue().strip(), row)

    async def test_terminal_output_renders_the_answer_as_a_markdown_panel(self) -> None:
        buffer = io.StringIO()
        console = Console(file=buffer, force_terminal=True, width=60, color_system=None)

        show_answer(console, "# Title\n\nSome **bold** text and a [link](https://example.test).\n\n| a | b |\n|---|---|\n| 1 | 2 |")

        out = buffer.getvalue()
        self.assertIn("Portfolio Manager", out)  # panel title
        self.assertIn("bold", out)
        self.assertNotIn("**", out)
        self.assertNotIn("|---|", out)  # table is drawn, not echoed raw

    async def test_session_works_on_a_terminal_console_with_spinner(self) -> None:
        code, output = await self.run_lines(["/analyze", "/exit"], trace=True, terminal=True)
        self.assertEqual(code, 0)
        self.assertIn("full_portfolio_analysis", output)

    async def test_text_in_brackets_is_not_treated_as_rich_markup(self) -> None:
        _, output = await self.run_lines(["/new [red]x.csv", "/exit"])
        self.assertIn("[red]x.csv", output)

    async def test_end_of_input_exits_cleanly(self) -> None:
        code, _ = await self.run_lines([])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
