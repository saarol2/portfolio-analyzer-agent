"""Portfolio CSV input contract and validation."""

import csv
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TextIO

REQUIRED_COLUMNS = (
    "Symbol",
    "Exchange",
    "Quantity",
    "AverageCostPerShare",
    "Currency",
)

# Initial currencies supported by the project; extend alongside FX-provider support.
SUPPORTED_CURRENCIES = frozenset(
    {"AUD", "CAD", "CHF", "DKK", "EUR", "GBP", "JPY", "NOK", "SEK", "USD"}
)

_DECIMAL_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


@dataclass(frozen=True)
class PortfolioHolding:
    symbol: str
    exchange: str
    quantity: Decimal
    average_cost_per_share: Decimal
    currency: str


@dataclass(frozen=True)
class Portfolio:
    holdings: tuple[PortfolioHolding, ...]


class PortfolioCsvError(ValueError):
    """Raised when a portfolio CSV does not satisfy the input contract."""

    def __init__(self, issues: list[str] | tuple[str, ...]) -> None:
        self.issues = tuple(issues)
        details = "\n".join(f"- {issue}" for issue in self.issues)
        super().__init__(f"Invalid portfolio CSV:\n{details}")


def load_portfolio_csv(path: str | Path) -> Portfolio:
    """Load and validate a UTF-8 (optionally BOM-prefixed) portfolio CSV."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return parse_portfolio_csv(stream)


def parse_portfolio_csv(stream: TextIO) -> Portfolio:
    """Parse CSV data with the required columns and return normalized holdings."""
    reader = csv.reader(stream, strict=True)
    try:
        raw_header = next(reader)
    except StopIteration as error:
        raise PortfolioCsvError(["The file is empty; a header row is required."]) from error
    except csv.Error as error:
        raise PortfolioCsvError([f"Line 1: malformed CSV ({error})."]) from error

    header = [column.strip() for column in raw_header]
    header_issues: list[str] = []
    duplicates = sorted({column for column in header if header.count(column) > 1})
    if duplicates:
        header_issues.append(f"Duplicate column names: {', '.join(duplicates)}.")

    missing = [column for column in REQUIRED_COLUMNS if column not in header]
    unexpected = [column for column in header if column not in REQUIRED_COLUMNS]
    if missing:
        header_issues.append(f"Missing required columns: {', '.join(missing)}.")
    if unexpected:
        header_issues.append(f"Unexpected columns: {', '.join(unexpected)}.")
    if header_issues:
        raise PortfolioCsvError(header_issues)

    column_indexes = {column: header.index(column) for column in REQUIRED_COLUMNS}
    holdings: list[PortfolioHolding] = []
    seen_symbols: dict[tuple[str, str], int] = {}
    issues: list[str] = []
    data_rows = 0

    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as error:
            issues.append(f"Line {reader.line_num}: malformed CSV ({error}).")
            break

        if not row or all(not value.strip() for value in row):
            continue

        data_rows += 1
        line_number = reader.line_num
        if len(row) != len(header):
            issues.append(
                f"Line {line_number}: expected {len(header)} fields, found {len(row)}."
            )
            continue

        values = {
            column: row[index].strip()
            for column, index in column_indexes.items()
        }
        row_issues: list[str] = []

        symbol = values["Symbol"].upper()
        exchange = values["Exchange"].upper()
        currency = values["Currency"].upper()

        if not symbol:
            row_issues.append("Symbol is required.")
        elif any(character.isspace() for character in symbol):
            row_issues.append("Symbol must not contain whitespace.")

        if not exchange:
            row_issues.append("Exchange is required.")
        elif any(character.isspace() for character in exchange):
            row_issues.append("Exchange must not contain whitespace.")

        quantity = _parse_decimal(
            values["Quantity"],
            field_name="Quantity",
            allow_zero=False,
            issues=row_issues,
        )
        average_cost = _parse_decimal(
            values["AverageCostPerShare"],
            field_name="AverageCostPerShare",
            allow_zero=True,
            issues=row_issues,
        )

        if currency not in SUPPORTED_CURRENCIES:
            supported = ", ".join(sorted(SUPPORTED_CURRENCIES))
            row_issues.append(
                f"Currency must be one of the currently supported codes: {supported}."
            )

        if row_issues:
            issues.extend(f"Line {line_number}: {issue}" for issue in row_issues)
            continue

        symbol_key = (symbol, exchange)
        if symbol_key in seen_symbols:
            issues.append(
                f"Line {line_number}: duplicate holding {symbol} on {exchange}; "
                f"first seen on line {seen_symbols[symbol_key]}."
            )
            continue
        seen_symbols[symbol_key] = line_number

        # Decimal parsing only returns None for invalid input; invalid rows are skipped above.
        if quantity is None or average_cost is None:
            continue
        holdings.append(
            PortfolioHolding(
                symbol=symbol,
                exchange=exchange,
                quantity=quantity,
                average_cost_per_share=average_cost,
                currency=currency,
            )
        )

    if not data_rows:
        issues.append("The file contains a header but no holdings.")
    if issues:
        raise PortfolioCsvError(issues)

    return Portfolio(holdings=tuple(holdings))


def _parse_decimal(
    value: str,
    *,
    field_name: str,
    allow_zero: bool,
    issues: list[str],
) -> Decimal | None:
    if not value:
        issues.append(f"{field_name} is required.")
        return None
    if not _DECIMAL_PATTERN.fullmatch(value):
        issues.append(f"{field_name} must be a plain decimal number.")
        return None

    try:
        number = Decimal(value)
    except InvalidOperation:
        issues.append(f"{field_name} is not a valid decimal number.")
        return None

    if not number.is_finite():
        issues.append(f"{field_name} must be finite.")
        return None
    if number < 0 or (not allow_zero and number == 0):
        comparison = "greater than zero" if not allow_zero else "zero or greater"
        issues.append(f"{field_name} must be {comparison}.")
        return None
    return number
