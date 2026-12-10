"""Annual and quarterly financial statements from Yahoo Finance.

Only the statement rows the analysis uses are kept. Each row maps a period end
date to a value in the company's financial currency (the provider reports the
currency separately, see ``CompanyFundamentals.financial_currency``).
"""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Callable, Mapping, Protocol

import pandas as pd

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
    def __init__(self, ticker_factory: Callable[[str], Any] | None = None) -> None:
        if ticker_factory is None:
            import yfinance

            ticker_factory = yfinance.Ticker
        self._ticker_factory = ticker_factory

    def get_company_statements(self, provider_symbol: str) -> CompanyStatements:
        symbol = provider_symbol.strip()
        if not symbol:
            raise ValueError("A Yahoo Finance symbol is required.")
        ticker = self._ticker_factory(symbol)
        warnings: list[str] = []
        groups: dict[str, list[pd.DataFrame]] = {"annual": [], "quarterly": []}
        for kind, names in (("annual", _ANNUAL), ("quarterly", _QUARTERLY)):
            for name in names:
                try:
                    frame = getattr(ticker, name)
                except Exception as error:  # yfinance raises many unrelated error types
                    warnings.append(f"Yahoo Finance {name} for {symbol} failed: {type(error).__name__}: {error}")
                    continue
                if isinstance(frame, pd.DataFrame) and not frame.empty:
                    groups[kind].append(frame)
                else:
                    warnings.append(f"Yahoo Finance returned no {name} for {symbol}.")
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
