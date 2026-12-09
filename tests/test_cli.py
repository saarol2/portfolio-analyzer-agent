import tempfile
import unittest
from pathlib import Path

from portfolio_analyzer.app import PortfolioChat
from portfolio_analyzer.cli import run_session

from fakes import CSV, ScriptedLlm, make_data


class CliTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.csv = str(Path(self.dir.name) / "p.csv")
        Path(self.csv).write_text(CSV, encoding="utf-8")

    def tearDown(self) -> None:
        self.dir.cleanup()

    async def run_lines(self, lines, csv=None, trace=False):
        data, *_ = make_data()
        chat = PortfolioChat(model=ScriptedLlm(), data=data)
        feed, out = iter(lines), []

        def read(_prompt):
            try:
                return next(feed)
            except StopIteration:
                raise EOFError from None

        code = await run_session(
            chat, csv or self.csv, base_currency="EUR", symbol_map=None, show_trace=trace,
            read=read, write=out.append,
        )
        return code, "\n".join(out)

    async def test_question_then_exit(self) -> None:
        code, output = await self.run_lines(["What is the volatility of AAA?", "/exit"])
        self.assertEqual(code, 0)
        self.assertIn("Portfolio Manager answer", output)

    async def test_analyze_command_runs_comprehensive_analysis(self) -> None:
        _, output = await self.run_lines(["/analyze", "/exit"], trace=True)
        self.assertIn("portfolio_manager -> full_portfolio_analysis", output)
        self.assertIn("risk_analyst -> get_portfolio_risk", output)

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

    async def test_end_of_input_exits_cleanly(self) -> None:
        code, _ = await self.run_lines([])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
