"""Annual and quarterly financial statements from Yahoo Finance.

Only the statement rows the analysis uses are kept. Each row maps a period end
date to a value in the company's financial currency (the provider reports the
currency separately, see ``CompanyFundamentals.financial_currency``).
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Callable, Mapping, Protocol
import time

import pandas as pd

from ..timing import TimingCollector
from .fundamentals import FundamentalsError

Series = Mapping[date, float]

# Yahoo's row labels differ between companies (e.g. "Total Revenue" or
# "Operating Revenue"), so every label of interest is kept and the analysis
# chooses between aliases.
STATEMENT_ROWS = frozenset(
    {
        "Total Revenue", "Operating Revenue", "Operating Income", "Net Income",
        "Net Income Common Stockholders", "EBITDA", "Normalized EBITDA", "EBIT",
        "Interest Expense", "Pretax Income", "Tax Provision", "Net Interest Income",
        "Other Income Expense", "Gain On Sale Of Security",
        "Operating Cash Flow", "Capital Expenditure", "Free Cash Flow",
        "Total Debt", "Cash Cash Equivalents And Short Term Investments",
        "Cash And Cash Equivalents", "Stockholders Equity", "Common Stock Equity",
        "Invested Capital", "Current Assets", "Current Liabilities",
        "Tangible Book Value", "Total Assets", "Gross Profit", "Total Unusual Items",
        "Selling General And Administration", "Research And Development",
        "Depreciation And Amortization",
        # Lines below pretax income: they separate consolidated profit from profit attributable
        # to the parent's shareholders, and show discontinued operations on their own.
        "Net Income Including Noncontrolling Interests", "Minority Interests",
        "Net Income Discontinuous Operations", "Net Income Continuous Operations",
        "Net Income From Continuing Operation Net Minority Interest", "Preferred Stock Dividends",
        "Special Income Charges", "Restructuring And Mergern Acquisition", "Impairment Of Capital Assets",
        "Write Off",
    }
)


class StatementsUnavailable(FundamentalsError):
    """Raised when Yahoo Finance returns no usable statements for a symbol."""


@dataclass(frozen=True)
class CompanyStatements:
    provider_symbol: str
    annual: Mapping[str, Series]
    quarterly: Mapping[str, Series]
    source: str
    fetched_at: datetime
    warnings: tuple[str, ...] = ()


class StatementsProvider(Protocol):
    def get_company_statements(self, provider_symbol: str) -> CompanyStatements:
        """Return normalized statements for a provider-specific symbol."""


_ANNUAL = ("income_stmt", "cashflow", "balance_sheet")
_QUARTERLY = ("quarterly_income_stmt", "quarterly_cashflow", "quarterly_balance_sheet")


def _rows_from_frames(frames: list[pd.DataFrame]) -> dict[str, dict[date, float]]:
    rows: dict[str, dict[date, float]] = {}
    for frame in frames:
        for label in STATEMENT_ROWS & set(frame.index):
            values = {
                pd.Timestamp(column).date(): float(value)
                for column, value in frame.loc[label].items()
                if pd.notna(value)
            }
            if values:
                rows.setdefault(label, {}).update(values)
    return rows


class YahooFinanceStatementsProvider:
    def __init__(
        self,
        ticker_factory: Callable[[str], Any] | None = None,
        *,
        max_workers: int = 1,
        timing: TimingCollector | None = None,
    ) -> None:
        if ticker_factory is None:
            import yfinance

            ticker_factory = yfinance.Ticker
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1.")
        self._ticker_factory = ticker_factory
        self._max_workers = max_workers
        self._timing = timing

    def set_timing(self, timing: TimingCollector | None) -> None:
        self._timing = timing

    def get_company_statements(self, provider_symbol: str) -> CompanyStatements:
        symbol = provider_symbol.strip()
        if not symbol:
            raise ValueError("A Yahoo Finance symbol is required.")
        ticker = self._ticker_factory(symbol)
        tasks = [
            (kind, name)
            for kind, names in (("annual", _ANNUAL), ("quarterly", _QUARTERLY))
            for name in names
        ]

        def fetch_one(item: tuple[str, str]) -> tuple[str, str, pd.DataFrame | None, str | None]:
            kind, name = item
            started = time.perf_counter()
            try:
                frame = getattr(ticker, name)
            except Exception as error:  # yfinance raises many unrelated error types
                if self._timing:
                    self._timing.record_data_request(
                        kind=f"statement:{name}", identifier=symbol,
                        from_cache=False, attempts=1, start_perf=started,
                        error=type(error).__name__,
                    )
                return kind, name, None, f"Yahoo Finance {name} for {symbol} failed: {type(error).__name__}: {error}"
            if self._timing:
                self._timing.record_data_request(
                    kind=f"statement:{name}", identifier=symbol,
                    from_cache=False, attempts=1, start_perf=started,
                )
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                return kind, name, frame, None
            return kind, name, None, f"Yahoo Finance returned no {name} for {symbol}."

        if self._max_workers == 1:
            fetched = [fetch_one(item) for item in tasks]
        else:
            with ThreadPoolExecutor(max_workers=min(self._max_workers, len(tasks))) as pool:
                fetched = list(pool.map(fetch_one, tasks))

        warnings: list[str] = []
        groups: dict[str, list[pd.DataFrame]] = {"annual": [], "quarterly": []}
        for kind, _name, frame, warning in fetched:
            if frame is not None:
                groups[kind].append(frame)
            elif warning is not None:
                warnings.append(warning)
        annual, quarterly = _rows_from_frames(groups["annual"]), _rows_from_frames(groups["quarterly"])
        if not annual and not quarterly:
            raise StatementsUnavailable(
                f"Yahoo Finance returned no financial statements for {symbol!r}. "
                + " ".join(warnings)
            )
        return CompanyStatements(
            provider_symbol=symbol,
            annual=annual,
            quarterly=quarterly,
            source="Yahoo Finance via yfinance",
            fetched_at=datetime.now(timezone.utc),
            warnings=tuple(warnings),
        )
