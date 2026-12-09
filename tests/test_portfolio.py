import io
import unittest
from decimal import Decimal
from pathlib import Path

from portfolio_analyzer.data.portfolio import (
    PortfolioCsvError,
    load_portfolio_csv,
    parse_portfolio_csv,
)


class PortfolioCsvTests(unittest.TestCase):
    SAMPLE = Path(__file__).resolve().parents[1] / "mock_positions.csv"

    @unittest.skipUnless(SAMPLE.exists(), "mock_positions.csv is git-ignored and absent")
    def test_loads_project_sample(self) -> None:
        sample_path = self.SAMPLE

        portfolio = load_portfolio_csv(sample_path)

        self.assertEqual(len(portfolio.holdings), 7)
        self.assertEqual(portfolio.holdings[0].symbol, "ATCO-B")
        self.assertEqual(portfolio.holdings[0].quantity, Decimal("50"))
        self.assertEqual(
            portfolio.holdings[0].average_cost_per_share, Decimal("185.51")
        )
        self.assertEqual(portfolio.holdings[0].currency, "SEK")

    def test_accepts_reordered_columns_and_normalizes_text(self) -> None:
        csv_text = (
            " Currency ,Quantity,Exchange,Symbol,AverageCostPerShare\n"
            " usd ,2,nasdaq, googl ,175.00\n"
        )

        holding = parse_portfolio_csv(io.StringIO(csv_text)).holdings[0]

        self.assertEqual(holding.symbol, "GOOGL")
        self.assertEqual(holding.exchange, "NASDAQ")
        self.assertEqual(holding.currency, "USD")

    def test_rejects_non_positive_quantity_and_negative_cost(self) -> None:
        csv_text = (
            "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
            "AAA,NASDAQ,0,10,USD\n"
            "BBB,NYSE,1,-1,USD\n"
        )

        with self.assertRaises(PortfolioCsvError) as error:
            parse_portfolio_csv(io.StringIO(csv_text))

        self.assertIn("Quantity must be greater than zero", str(error.exception))
        self.assertIn("AverageCostPerShare must be zero or greater", str(error.exception))

    def test_rejects_unsupported_currency(self) -> None:
        csv_text = (
            "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
            "AAA,NASDAQ,1,10,XYZ\n"
        )

        with self.assertRaises(PortfolioCsvError) as error:
            parse_portfolio_csv(io.StringIO(csv_text))

        self.assertIn("currently supported codes", str(error.exception))

    def test_rejects_duplicate_symbol_and_exchange_case_insensitively(self) -> None:
        csv_text = (
            "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
            "aaa,nasdaq,1,10,USD\n"
            "AAA,NASDAQ,2,11,USD\n"
        )

        with self.assertRaises(PortfolioCsvError) as error:
            parse_portfolio_csv(io.StringIO(csv_text))

        self.assertIn("duplicate holding AAA on NASDAQ", str(error.exception))

    def test_reports_missing_columns_and_malformed_row_width(self) -> None:
        missing_column_csv = "Symbol,Exchange,Quantity,Currency\nAAA,NASDAQ,1,USD\n"
        malformed_row_csv = (
            "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
            "AAA,NASDAQ,1,10,USD,extra\n"
        )

        with self.assertRaises(PortfolioCsvError) as missing_error:
            parse_portfolio_csv(io.StringIO(missing_column_csv))
        with self.assertRaises(PortfolioCsvError) as row_error:
            parse_portfolio_csv(io.StringIO(malformed_row_csv))

        self.assertIn("AverageCostPerShare", str(missing_error.exception))
        self.assertIn("expected 5 fields, found 6", str(row_error.exception))

    def test_ignores_blank_rows_but_rejects_empty_portfolio(self) -> None:
        csv_text = (
            "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
            "\n"
            " AAA , NASDAQ , 1 , 10 , USD \n"
            " , , , , \n"
        )

        portfolio = parse_portfolio_csv(io.StringIO(csv_text))
        self.assertEqual(len(portfolio.holdings), 1)

        with self.assertRaises(PortfolioCsvError) as error:
            parse_portfolio_csv(
                io.StringIO(
                    "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n\n"
                )
            )
        self.assertIn("no holdings", str(error.exception))


if __name__ == "__main__":
    unittest.main()
