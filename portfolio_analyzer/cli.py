"""Interactive terminal front end for the Portfolio Manager."""

import argparse
import asyncio
from pathlib import Path
from typing import Callable, Sequence

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .app import PortfolioChat, TurnResult
from .data.portfolio import PortfolioCsvError
from .data.symbols import SymbolMapError, YahooSymbolResolutionError

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HELP = """\
Commands:
  /analyze        comprehensive analysis (financial, news and risk specialists)
  /new [csv]      start a new conversation, optionally with another portfolio
  /trace          toggle display of which agents and tools were used
  /timing         toggle per-phase, model, tool and Yahoo Finance timing output
  /help           show this help
  /exit           quit
Anything else is sent to the Portfolio Manager, e.g.
  Why is Novo Nordisk one of my riskier holdings?
  How does it compare with Eli Lilly?
  What if I halved my Amazon position?"""

ANALYZE_PROMPT = (
    "Run a comprehensive analysis of my whole portfolio: company-by-company "
    "financial assessment for every holding, key financial and business "
    "developments across the portfolio, and interpreted portfolio risk. "
    "Present a concise combined report of about 500-600 words without filler."
)

LOAD_ERRORS = (PortfolioCsvError, SymbolMapError, YahooSymbolResolutionError, OSError)


def show_answer(console: Console, text: str) -> None:
    """Markdown in a panel on a terminal; the raw text when piped or redirected."""
    if console.is_terminal:
        console.print(Panel(Markdown(text), title="Portfolio Manager", border_style="green"))
    else:
        console.print(text, markup=False, highlight=False, soft_wrap=True)


def format_trace(result: TurnResult) -> str:
    lines = ["  [trace]"]
    for call in result.calls:
        parts = []
        for k, v in call.args.items():
            if k == "request":
                continue
            rendered = repr(v)
            if len(rendered) > 50:
                rendered = rendered[:47] + "..."
            parts.append(f"{k}={rendered}")
        suffix = f"({', '.join(parts)})" if parts else ""
        lines.append(f"    {call.agent} -> {call.tool}{suffix}")
    return "\n".join(lines)


async def run_session(
    chat: PortfolioChat,
    csv_path: str,
    *,
    base_currency: str,
    symbol_map: str | None,
    show_trace: bool,
    show_timing: bool | None = None,
    console: Console | None = None,
    read: Callable[[str], str] | None = None,
) -> int:
    console = console or Console()
    read = read or (lambda prompt: console.input(f"[bold cyan]{prompt}[/]"))
    if show_timing is not None:
        chat.timing_enabled = show_timing
    timing_on = bool(getattr(chat, "timing_enabled", False))

    def write(text: str, *, style: str | None = None) -> None:
        console.print(text, style=style, markup=False, highlight=False, soft_wrap=True)

    try:
        await chat.start(csv_path, base_currency=base_currency, symbol_map=symbol_map)
    except LOAD_ERRORS as error:
        write(f"Could not load portfolio: {error}", style="red")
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
        if command == "/timing":
            timing_on = not timing_on
            chat.timing_enabled = timing_on
            write(f"Timing {'on' if timing_on else 'off'}.")
            continue
        if command == "/new":
            path = argument.strip() or csv_path
            try:
                await chat.start(path, base_currency=base_currency, symbol_map=symbol_map)
            except LOAD_ERRORS as error:
                write(f"Could not load portfolio: {error}. Keeping the current conversation.", style="red")
                continue
            csv_path = path
            write(f"New conversation started with {csv_path}.")
            continue
        prompt = ANALYZE_PROMPT if command == "/analyze" else line
        try:
            with console.status("Working...", spinner="dots"):
                result = await chat.ask(prompt)
        except Exception as error:  # keep the conversation alive after a failed turn
            write(f"The request failed ({type(error).__name__}: {error}). Please try again.", style="red")
            continue
        write("")
        show_answer(console, result.text or "(no response)")
        if result.unverified_links:
            write(
                "Warning: these links were not retrieved by any tool and may be wrong: "
                + ", ".join(result.unverified_links),
                style="yellow",
            )
        if show_trace:
            write(format_trace(result), style="dim")
        if timing_on and result.timing is not None:
            write(result.timing.format_report(), style="dim")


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
    parser.add_argument("--timing", action="store_true", help="Show timing breakdown for each answer.")
    args = parser.parse_args(argv)
    chat = PortfolioChat(enable_timing=True if args.timing else None)
    return asyncio.run(
        run_session(
            chat,
            args.portfolio,
            base_currency=args.base_currency,
            symbol_map=args.symbol_map,
            show_trace=args.trace,
            show_timing=True if args.timing else None,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
