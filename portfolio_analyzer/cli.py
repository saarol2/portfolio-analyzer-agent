"""Interactive terminal front end for the Portfolio Manager."""

import argparse
import asyncio
from pathlib import Path
from typing import Callable, Sequence

from .app import PortfolioChat, TurnResult
from .data.portfolio import PortfolioCsvError
from .data.symbols import SymbolMapError, YahooSymbolResolutionError

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HELP = """\
Commands:
  /analyze        comprehensive analysis (financial, news and risk specialists)
  /new [csv]      start a new conversation, optionally with another portfolio
  /trace          toggle display of which agents and tools were used
  /help           show this help
  /exit           quit
Anything else is sent to the Portfolio Manager, e.g.
  Why is Novo Nordisk one of my riskier holdings?
  How does it compare with Eli Lilly?
  What if I halved my Amazon position?"""

ANALYZE_PROMPT = (
    "Run a comprehensive analysis of my whole portfolio: financial position of "
    "the holdings and their competitors, recent news, and portfolio risk. "
    "Then present one combined report."
)

LOAD_ERRORS = (PortfolioCsvError, SymbolMapError, YahooSymbolResolutionError, OSError)


def format_trace(result: TurnResult) -> str:
    lines = ["  [trace]"]
    for call in result.calls:
        lines.append(f"    {call.agent} -> {call.tool}")
    return "\n".join(lines)


async def run_session(
    chat: PortfolioChat,
    csv_path: str,
    *,
    base_currency: str,
    symbol_map: str | None,
    show_trace: bool,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> int:
    try:
        await chat.start(csv_path, base_currency=base_currency, symbol_map=symbol_map)
    except LOAD_ERRORS as error:
        write(f"Could not load portfolio: {error}")
        return 2
    write(f"Loaded {csv_path}. Type /analyze for a full analysis, /help for commands.")

    while True:
        try:
            line = read("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not line:
            continue
        command, _, argument = line.partition(" ")
        if command in ("/exit", "/quit"):
            return 0
        if command == "/help":
            write(HELP)
            continue
        if command == "/trace":
            show_trace = not show_trace
            write(f"Trace {'on' if show_trace else 'off'}.")
            continue
        if command == "/new":
            path = argument.strip() or csv_path
            try:
                await chat.start(path, base_currency=base_currency, symbol_map=symbol_map)
            except LOAD_ERRORS as error:
                write(f"Could not load portfolio: {error}. Keeping the current conversation.")
                continue
            csv_path = path
            write(f"New conversation started with {csv_path}.")
            continue
        prompt = ANALYZE_PROMPT if command == "/analyze" else line
        write("Working...")
        try:
            result = await chat.ask(prompt)
        except Exception as error:  # keep the conversation alive after a failed turn
            write(f"The request failed ({type(error).__name__}: {error}). Please try again.")
            continue
        write(f"\n{result.text or '(no response)'}")
        if show_trace:
            write(format_trace(result))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chat with a Portfolio Manager agent about your stock portfolio."
    )
    parser.add_argument(
        "portfolio",
        nargs="?",
        default=str(PROJECT_ROOT / "mock_positions.csv"),
        help="Portfolio CSV path (default: mock_positions.csv).",
    )
    parser.add_argument("--symbol-map", help="JSON file overriding Yahoo tickers, keyed by SYMBOL|EXCHANGE.")
    parser.add_argument("--base-currency", default="EUR", help="Reporting currency (default: EUR).")
    parser.add_argument("--trace", action="store_true", help="Show agent and tool calls for each answer.")
    args = parser.parse_args(argv)
    chat = PortfolioChat()
    return asyncio.run(
        run_session(
            chat,
            args.portfolio,
            base_currency=args.base_currency,
            symbol_map=args.symbol_map,
            show_trace=args.trace,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
