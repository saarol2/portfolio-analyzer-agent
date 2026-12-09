"""Deterministic financial analysis from statements: growth, profitability,
cash flow, financial health and valuation, plus data-quality checks.

Everything here is plain calculation. Each figure carries the period it
describes (``basis``) and a ready-to-quote ``display`` string, so no later step
has to format numbers or guess currencies. Where Yahoo's headline figures
disagree with its own statements, a flag says so and the statement-derived value
is used.

Financial companies (banks, insurers) get a different metric set: debt, EBITDA
and free-cash-flow measures are not meaningful for them.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Mapping, Sequence

from ..data.financial_statements import CompanyStatements, Series
from ..data.fundamentals import CompanyFundamentals

# Thresholds for flags and for "notable developments" worth researching.
MARGIN_SUSPICIOUS = 0.40  # non-financial net margin above this deserves a look
NON_OPERATING_SHARE = 0.20  # non-operating gains as share of pretax income
REVENUE_BASIS_RATIO = (0.5, 2.0)  # trailing revenue / last fiscal-year revenue outside this: different bases
HEADLINE_MISMATCH = 0.25  # Yahoo headline FCF vs statement-derived FCF
TTM_MISMATCH = 0.10  # statement TTM vs Yahoo headline TTM
CAPEX_SURGE = 1.40
GROWTH_SHIFT = 0.10
MARGIN_SHIFT = 0.03
LEVERAGE_HIGH = 3.0
STALE_DAYS = 200
CAPEX_OCF_HIGH = 0.60
NET_INCOME_DECLINE = -0.20
PE_LOW, PE_HIGH = 12.0, 40.0

REVENUE = ("Total Revenue", "Operating Revenue")
NET_INCOME = ("Net Income", "Net Income Common Stockholders")
EBITDA = ("EBITDA", "Normalized EBITDA")
EBIT = ("EBIT", "Operating Income")
CASH = ("Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")
EQUITY = ("Stockholders Equity", "Common Stock Equity")


@dataclass(frozen=True)
class Figure:
    name: str
    value: float | None
    unit: str  # "percent" | "multiple" | "amount"
    currency: str | None
    basis: str
    display: str
    note: str | None = None


@dataclass(frozen=True)
class Flag:
    severity: str  # "warning" | "info"
    code: str
    message: str


@dataclass(frozen=True)
class Development:
    """An unusual change that is worth explaining with evidence.

    ``candidate_causes`` are hypotheses to test against sources, not findings.
    """

    code: str
    summary: str
    research_topic: str
    candidate_causes: tuple[str, ...]
    research_period: str = ""  # period to search for, when it is not the latest quarter


@dataclass
class FinancialAnalysis:
    provider_symbol: str
    company_name: str | None
    sector: str | None
    industry: str | None
    profile: str  # "standard" | "financial"
    currency: str | None
    fiscal_year_end: date | None
    ttm_end: date | None
    groups: dict[str, list[Figure]] = field(default_factory=dict)
    unavailable: list[str] = field(default_factory=list)
    history: dict[str, list[dict[str, object]]] = field(default_factory=dict)
    history_table: dict[str, object] | None = None
    non_operating: dict[str, object] | None = None
    flags: list[Flag] = field(default_factory=list)
    developments: list[Development] = field(default_factory=list)

    def figure(self, name: str) -> Figure | None:
        return next((f for group in self.groups.values() for f in group if f.name == name), None)


def format_amount(value: float, currency: str | None) -> str:
    """e.g. 'SEK 176.2B'. Always the ISO code, never a symbol, so currencies
    cannot be confused."""
    code = currency or "(currency not reported)"
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            return f"{'-' if value < 0 else ''}{code} {abs(value) / limit:,.1f}{suffix}"
    return f"{code} {value:,.0f}"


def _pick(rows: Mapping[str, Series], aliases: Sequence[str]) -> Series:
    for alias in aliases:
        if rows.get(alias):
            return rows[alias]
    return {}


def _recent(series: Series, count: int) -> list[tuple[date, float]]:
    return sorted(series.items(), reverse=True)[:count]


def _ttm(series: Series) -> tuple[date, float] | None:
    """Sum of the latest four quarters, only if they really are consecutive."""
    latest = _recent(series, 4)
    if len(latest) < 4:
        return None
    for (newer, _), (older, _) in zip(latest, latest[1:]):
        if not 60 <= (newer - older).days <= 125:
            return None
    return latest[0][0], sum(value for _, value in latest)


def _balance(quarterly: Series, annual: Series) -> tuple[date, float] | None:
    for series in (quarterly, annual):
        latest = _recent(series, 1)
        if latest:
            return latest[0]
    return None


def _same_quarter_last_year(series: Series, end: date) -> float | None:
    for day, value in series.items():
        if abs((end - day).days - 365) <= 20:
            return value
    return None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _growth(new: float | None, old: float | None) -> float | None:
    # Growth from a zero or negative base is not meaningful.
    if new is None or old is None or old <= 0:
        return None
    return new / old - 1


class _Builder:
    def __init__(self, analysis: FinancialAnalysis) -> None:
        self.analysis = analysis

    def add(self, group: str, name: str, value: float | None, unit: str, basis: str,
            note: str | None = None, currency: str | None = None) -> None:
        if value is None:
            self.analysis.unavailable.append(name)
            return
        if unit == "percent":
            display = f"{value * 100:.1f}%"
        elif unit == "multiple":
            display = f"{value:.1f}x"
        else:
            display = format_amount(value, currency)
        self.analysis.groups.setdefault(group, []).append(
            Figure(name, value, unit, currency if unit == "amount" else None, basis, display, note)
        )


def analyze_financials(
    fundamentals: CompanyFundamentals,
    statements: CompanyStatements,
    *,
    today: date | None = None,
) -> FinancialAnalysis:
    today = today or date.today()
    annual, quarterly = statements.annual, statements.quarterly
    currency = fundamentals.financial_currency
    financial = fundamentals.sector == "Financial Services"
    revenue_a, revenue_q = _pick(annual, REVENUE), _pick(quarterly, REVENUE)
    income_a, income_q = _pick(annual, NET_INCOME), _pick(quarterly, NET_INCOME)
    equity_a, equity_q = _pick(annual, EQUITY), _pick(quarterly, EQUITY)

    revenue_ttm = _ttm(revenue_q)
    income_ttm = _ttm(income_q)
    # Yahoo's annual and quarterly revenue are sometimes on different bases
    # (e.g. gross vs net sales). Trailing revenue overlaps nine months with the
    # last fiscal year, so a 2x gap cannot be real growth; do not mix them.
    last_fy_revenue = _recent(revenue_a, 1)
    revenue_basis_mismatch = bool(
        last_fy_revenue and revenue_ttm and last_fy_revenue[0][1] > 0
        and not REVENUE_BASIS_RATIO[0] <= revenue_ttm[1] / last_fy_revenue[0][1] <= REVENUE_BASIS_RATIO[1]
    )
    if revenue_basis_mismatch:
        revenue_a = {}
    ttm_end = (revenue_ttm or income_ttm or (None, None))[0]
    fy = _recent(income_a or revenue_a, 1)
    analysis = FinancialAnalysis(
        provider_symbol=fundamentals.provider_symbol,
        company_name=fundamentals.company_name,
        sector=fundamentals.sector,
        industry=fundamentals.industry,
        profile="financial" if financial else "standard",
        currency=currency,
        fiscal_year_end=fy[0][0] if fy else None,
        ttm_end=ttm_end,
    )
    build = _Builder(analysis)
    fy_basis = lambda d: f"fiscal year ending {d}"  # noqa: E731
    ttm_basis = f"trailing 12 months ending {ttm_end}"

    def fy_value(series: Series, k: int = 0) -> tuple[date, float] | None:
        items = _recent(series, k + 1)
        return items[k] if len(items) > k else None

    # ---- growth -----------------------------------------------------------
    rev0, rev1, rev3 = fy_value(revenue_a), fy_value(revenue_a, 1), fy_value(revenue_a, 3)
    if rev0 and rev1:
        build.add("growth", "revenue_growth_fy", _growth(rev0[1], rev1[1]), "percent",
                  f"{fy_basis(rev0[0])} vs prior fiscal year")
    else:
        analysis.unavailable.append("revenue_growth_fy")
    if rev0 and rev3 and rev3[1] > 0 and rev0[1] > 0:
        build.add("growth", "revenue_cagr_3y", (rev0[1] / rev3[1]) ** (1 / 3) - 1, "percent",
                  f"compound annual growth, fiscal years ending {rev3[0]} to {rev0[0]}")
    latest_rev_q = _recent(revenue_q, 1)
    if latest_rev_q:
        end, value = latest_rev_q[0]
        build.add("growth", "revenue_growth_latest_quarter_yoy",
                  _growth(value, _same_quarter_last_year(revenue_q, end)), "percent",
                  f"quarter ending {end} vs same quarter a year earlier")
    ni0, ni1 = fy_value(income_a), fy_value(income_a, 1)
    if ni0 and ni1:
        build.add("growth", "net_income_growth_fy", _growth(ni0[1], ni1[1]), "percent",
                  f"{fy_basis(ni0[0])} vs prior fiscal year")
    latest_ni_q = _recent(income_q, 1)
    if latest_ni_q:
        end, value = latest_ni_q[0]
        build.add("growth", "net_income_growth_latest_quarter_yoy",
                  _growth(value, _same_quarter_last_year(income_q, end)), "percent",
                  f"quarter ending {end} vs same quarter a year earlier")

    # ---- profitability ----------------------------------------------------
    op_a, op_q = _pick(annual, ("Operating Income",)), _pick(quarterly, ("Operating Income",))
    op_ttm = _ttm(op_q)
    op0 = fy_value(op_a)
    op_margin_fy = _ratio(op0[1], rev0[1]) if op0 and rev0 and op0[0] == rev0[0] else None
    op_margin_ttm = _ratio(op_ttm[1], revenue_ttm[1]) if op_ttm and revenue_ttm else None
    net_margin_fy = _ratio(ni0[1], rev0[1]) if ni0 and rev0 and ni0[0] == rev0[0] else None
    net_margin_ttm = _ratio(income_ttm[1], revenue_ttm[1]) if income_ttm and revenue_ttm else None
    if not financial:
        build.add("profitability", "operating_margin_fy", op_margin_fy, "percent", fy_basis(op0[0]) if op0 else "")
        build.add("profitability", "operating_margin_ttm", op_margin_ttm, "percent", ttm_basis)
    build.add("profitability", "net_margin_fy", net_margin_fy, "percent", fy_basis(ni0[0]) if ni0 else "")
    build.add("profitability", "net_margin_ttm", net_margin_ttm, "percent", ttm_basis)
    eq_latest = _balance(equity_q, equity_a)
    eq0, eq1 = fy_value(equity_a), fy_value(equity_a, 1)
    if ni0 and eq0 and eq1 and eq0[1] > 0 and eq1[1] > 0:
        build.add("profitability", "roe_fy", ni0[1] / ((eq0[1] + eq1[1]) / 2), "percent",
                  f"{fy_basis(ni0[0])}, net income / average equity")
    if income_ttm and eq_latest and eq_latest[1] > 0:
        build.add("profitability", "roe_ttm", income_ttm[1] / eq_latest[1], "percent",
                  f"{ttm_basis}, net income / equity at {eq_latest[0]}")
    if not financial and op0:
        pretax, tax = fy_value(_pick(annual, ("Pretax Income",))), fy_value(_pick(annual, ("Tax Provision",)))
        capital0, capital1 = fy_value(_pick(annual, ("Invested Capital",))), fy_value(_pick(annual, ("Invested Capital",)), 1)
        if pretax and tax and pretax[1] > 0 and capital0 and capital0[1] > 0:
            tax_rate = min(max(tax[1] / pretax[1], 0.0), 0.5)
            capital = (capital0[1] + capital1[1]) / 2 if capital1 and capital1[1] > 0 else capital0[1]
            build.add("profitability", "roic_fy", op0[1] * (1 - tax_rate) / capital, "percent",
                      f"{fy_basis(op0[0])}, operating income after tax / invested capital",
                      note=f"tax rate {tax_rate * 100:.1f}% = tax provision / pretax income")
        else:
            analysis.unavailable.append("roic_fy")

    # ---- cash flow, financial health (non-financial companies) -----------
    ocf_q, capex_q = _pick(quarterly, ("Operating Cash Flow",)), _pick(quarterly, ("Capital Expenditure",))
    ocf_a, capex_a = _pick(annual, ("Operating Cash Flow",)), _pick(annual, ("Capital Expenditure",))
    ocf_ttm, capex_ttm = _ttm(ocf_q), _ttm(capex_q)
    ocf0, capex0 = fy_value(ocf_a), fy_value(capex_a)
    fcf_ttm = ocf_ttm[1] - abs(capex_ttm[1]) if ocf_ttm and capex_ttm else None
    fcf_fy = ocf0[1] - abs(capex0[1]) if ocf0 and capex0 and ocf0[0] == capex0[0] else None
    if not financial:
        if ocf_ttm:
            build.add("cash_flow", "operating_cash_flow_ttm", ocf_ttm[1], "amount", ttm_basis, currency=currency)
        if capex_ttm:
            build.add("cash_flow", "capital_expenditure_ttm", abs(capex_ttm[1]), "amount", ttm_basis, currency=currency)
        build.add("cash_flow", "free_cash_flow_ttm", fcf_ttm, "amount", ttm_basis,
                  note="operating cash flow minus capital expenditure", currency=currency)
        build.add("cash_flow", "free_cash_flow_fy", fcf_fy, "amount", fy_basis(ocf0[0]) if ocf0 else "",
                  note="operating cash flow minus capital expenditure", currency=currency)
        if capex0:
            build.add("cash_flow", "capital_expenditure_fy", abs(capex0[1]), "amount", fy_basis(capex0[0]), currency=currency)
        build.add("cash_flow", "fcf_margin_ttm", _ratio(fcf_ttm, revenue_ttm[1] if revenue_ttm else None), "percent", ttm_basis)
        build.add("cash_flow", "capex_to_revenue_ttm",
                  _ratio(abs(capex_ttm[1]) if capex_ttm else None, revenue_ttm[1] if revenue_ttm else None), "percent", ttm_basis)
        build.add("cash_flow", "fcf_conversion_ttm", _ratio(fcf_ttm, income_ttm[1] if income_ttm else None), "multiple",
                  f"{ttm_basis}, free cash flow / net income")

        debt = _balance(_pick(quarterly, ("Total Debt",)), _pick(annual, ("Total Debt",)))
        cash = _balance(_pick(quarterly, CASH), _pick(annual, CASH))
        ebitda_ttm = _ttm(_pick(quarterly, EBITDA))
        net_debt = debt[1] - cash[1] if debt and cash else None
        if cash:
            build.add("financial_health", "cash_and_short_term_investments", cash[1], "amount", f"balance sheet at {cash[0]}", currency=currency)
        if debt:
            build.add("financial_health", "total_debt", debt[1], "amount", f"balance sheet at {debt[0]}", currency=currency)
        build.add("financial_health", "net_debt", net_debt, "amount", f"balance sheet at {debt[0] if debt else '?'}",
                  note="negative means net cash", currency=currency)
        build.add("financial_health", "net_debt_to_ebitda_ttm",
                  _ratio(net_debt, ebitda_ttm[1] if ebitda_ttm and ebitda_ttm[1] > 0 else None), "multiple", ttm_basis)
        ebit0, interest0 = fy_value(_pick(annual, EBIT)), fy_value(_pick(annual, ("Interest Expense",)))
        if ebit0 and interest0 and interest0[1] > 0:
            build.add("financial_health", "interest_coverage_fy", ebit0[1] / interest0[1], "multiple",
                      f"{fy_basis(ebit0[0])}, EBIT / interest expense")
        ca, cl = _balance(_pick(quarterly, ("Current Assets",)), _pick(annual, ("Current Assets",))), _balance(_pick(quarterly, ("Current Liabilities",)), _pick(annual, ("Current Liabilities",)))
        if ca and cl:
            build.add("financial_health", "current_ratio", _ratio(ca[1], cl[1]), "multiple", f"balance sheet at {ca[0]}")
    else:
        nii_a = _pick(annual, ("Net Interest Income",))
        n0, n1 = fy_value(nii_a), fy_value(nii_a, 1)
        if n0 and n1:
            build.add("growth", "net_interest_income_growth_fy", _growth(n0[1], n1[1]), "percent",
                      f"{fy_basis(n0[0])} vs prior fiscal year")
        tbv = _balance(_pick(quarterly, ("Tangible Book Value",)), _pick(annual, ("Tangible Book Value",)))
        if income_ttm and tbv and tbv[1] > 0:
            build.add("profitability", "rotce_approx_ttm", income_ttm[1] / tbv[1], "percent",
                      f"{ttm_basis}, net income / tangible book value at {tbv[0]}",
                      note="approximation from Yahoo data, not the bank's reported ROTCE")
        analysis.unavailable.extend(["cet1_ratio", "net_interest_margin", "reported_rotce"])

    # ---- valuation --------------------------------------------------------
    metrics = fundamentals.metrics
    market_cap = float(metrics["market_cap"].value) if "market_cap" in metrics and metrics["market_cap"].value is not None else None
    currency_ok = (
        fundamentals.quote_currency is not None
        and currency is not None
        and fundamentals.quote_currency == currency
    )
    for name in ("trailing_pe", "forward_pe"):
        metric = metrics.get(name)
        basis = "trailing 12 months earnings" if name == "trailing_pe" else "forward analyst estimate"
        build.add("valuation", name, float(metric.value) if metric and metric.value is not None else None, "multiple", basis)
    if market_cap is not None and currency_ok:
        build.add("valuation", "price_to_sales_ttm", _ratio(market_cap, revenue_ttm[1] if revenue_ttm else None), "multiple", f"market cap / revenue, {ttm_basis}")
        if eq_latest and eq_latest[1] > 0:
            build.add("valuation", "price_to_book", market_cap / eq_latest[1], "multiple", f"market cap / equity at {eq_latest[0]}")
        if financial:
            tbv_latest = _balance(_pick(quarterly, ("Tangible Book Value",)), _pick(annual, ("Tangible Book Value",)))
            if tbv_latest and tbv_latest[1] > 0:
                build.add("valuation", "price_to_tangible_book", market_cap / tbv_latest[1], "multiple", f"market cap / tangible book value at {tbv_latest[0]}")
        else:
            build.add("valuation", "fcf_yield_ttm", _ratio(fcf_ttm, market_cap), "percent", f"{ttm_basis} free cash flow / market cap")
            debt_v = _balance(_pick(quarterly, ("Total Debt",)), _pick(annual, ("Total Debt",)))
            cash_v = _balance(_pick(quarterly, CASH), _pick(annual, CASH))
            ebitda_v = _ttm(_pick(quarterly, EBITDA))
            if debt_v and cash_v and ebitda_v and ebitda_v[1] > 0:
                build.add("valuation", "ev_to_ebitda_ttm", (market_cap + debt_v[1] - cash_v[1]) / ebitda_v[1], "multiple",
                          f"(market cap + debt - cash) / EBITDA, {ttm_basis}",
                          note="enterprise value excludes minority-interest and lease adjustments")
    elif market_cap is not None:
        analysis.unavailable.extend(["price_to_sales_ttm", "price_to_book", "fcf_yield_ttm", "ev_to_ebitda_ttm"])

    # ---- earnings quality: non-operating income -----------------------------
    other_ttm, pretax_ttm = _ttm_of(statements, "Other Income Expense"), _ttm_of(statements, "Pretax Income")
    if not financial and other_ttm is not None and pretax_ttm and pretax_ttm > 0 and other_ttm / pretax_ttm > NON_OPERATING_SHARE:
        tax_ttm = _ttm_of(statements, "Tax Provision")
        rate = min(max(tax_ttm / pretax_ttm, 0.0), 0.5) if tax_ttm is not None else None
        gains_ttm = _ttm_of(statements, "Gain On Sale Of Security")
        analysis.non_operating = {
            "period": ttm_basis,
            "non_operating_income": format_amount(other_ttm, currency),
            "share_of_pretax_income": f"{other_ttm / pretax_ttm * 100:.0f}%",
            "securities_gains_line": format_amount(gains_ttm, currency) if gains_ttm is not None else "not reported by Yahoo",
            "composition_note": (
                "Yahoo reports only these lines; it does not say what the gains consist of (for example "
                "unrealised revaluation of equity holdings vs realised sales). Verify in the company's "
                "filings (income statement, 'other income (expense), net' note)."),
        }
        if income_ttm and rate is not None and market_cap is not None and currency_ok:
            core_income = income_ttm[1] - other_ttm * (1 - rate)
            analysis.non_operating["net_income_excluding_non_operating_approx"] = format_amount(core_income, currency)
            reported_pe = metrics.get("trailing_pe")
            analysis.non_operating["adjusted_pe_method"] = (
                f"Adjusted P/E = market cap {format_amount(market_cap, currency)} / (statement net income "
                f"{format_amount(income_ttm[1], currency)} - non-operating income {format_amount(other_ttm, currency)} x (1 - tax rate "
                f"{rate * 100:.1f}%)) = {format_amount(core_income, currency)}, {ttm_basis}. It is an APPROXIMATION: "
                "Yahoo's 'other income (expense)' line may include more than securities gains, the tax rate on the "
                "gains is assumed to equal the company's average rate, and Yahoo's reported P/E may use a different "
                "earnings figure than the statements.")
            if reported_pe is not None and reported_pe.value is not None:
                analysis.non_operating["reported_trailing_pe"] = f"{float(reported_pe.value):.1f}x"
            if core_income > 0:
                build.add("valuation", "trailing_pe_excluding_non_operating_approx", market_cap / core_income, "multiple",
                          f"market cap / (net income - after-tax non-operating income), {ttm_basis}",
                          note=f"approximation; tax rate {rate * 100:.1f}%; compare with the reported trailing P/E, which includes the gains")

    # ---- multi-year table ---------------------------------------------------
    _history_table(analysis, annual, quarterly, revenue_a, income_a, op_a, ocf_a, capex_a, ttm_end,
                   revenue_ttm, income_ttm, op_ttm, fcf_ttm, capex_ttm, financial, currency)

    # ---- history ----------------------------------------------------------
    def history(name: str, series: Series, transform=lambda v: v) -> None:
        points = [
            {"period_end": d.isoformat(), "value": transform(v), "display": format_amount(transform(v), currency)}
            for d, v in sorted(series.items(), reverse=True)[:4]
        ]
        if points:
            analysis.history[name] = points

    history("revenue_by_fiscal_year", revenue_a)
    history("net_income_by_fiscal_year", income_a)
    if not financial:
        history("operating_income_by_fiscal_year", op_a)
        history("operating_cash_flow_by_fiscal_year", ocf_a)
        history("capital_expenditure_by_fiscal_year", capex_a, abs)

    _quality_flags(analysis, fundamentals, statements, today=today, ttm=dict(
        revenue=revenue_ttm, income=income_ttm, fcf=fcf_ttm, ocf=ocf_ttm, net_margin=net_margin_ttm,
        currency_ok=currency_ok, revenue_basis_mismatch=revenue_basis_mismatch,
        fy_revenue=last_fy_revenue[0] if last_fy_revenue else None))
    _developments(analysis, fcf_ttm=fcf_ttm, fcf_fy=fcf_fy, capex_ttm=capex_ttm, capex0=capex0,
                  op_margin_ttm=op_margin_ttm, op_margin_fy=op_margin_fy, financial=financial, ocf_ttm=ocf_ttm)
    return analysis


def _quality_flags(
    analysis: FinancialAnalysis,
    fundamentals: CompanyFundamentals,
    statements: CompanyStatements,
    *,
    today: date,
    ttm: Mapping[str, object],
) -> None:
    flags = analysis.flags
    currency = analysis.currency
    financial = analysis.profile == "financial"
    for warning in statements.warnings:
        flags.append(Flag("info", "provider_warning", warning))
    if not ttm["currency_ok"]:
        flags.append(Flag(
            "warning", "currency_mismatch",
            f"Share price currency ({fundamentals.quote_currency}) and reporting currency ({currency}) "
            "differ or are unknown, so market-cap-based valuation ratios were not calculated."))
    if ttm["revenue_basis_mismatch"]:
        fy_end, fy_revenue = ttm["fy_revenue"]
        flags.append(Flag(
            "warning", "revenue_basis_mismatch",
            f"Yahoo's annual revenue for the fiscal year ending {fy_end} ({format_amount(fy_revenue, currency)}) is "
            f"inconsistent with the quarterly revenue for the last four quarters ({format_amount(ttm['revenue'][1], currency)}); "
            "the annual series is probably on a different basis (e.g. gross rather than net sales). Revenue-based "
            "fiscal-year ratios were not calculated; use the trailing-12-month figures."))
    if ttm["revenue"] is None and ttm["income"] is None:
        quarters = sorted((statements.quarterly.get(label) or {} for label in REVENUE if statements.quarterly.get(label)), key=len, reverse=True)
        dates = ", ".join(str(d) for d in sorted(quarters[0], reverse=True)[:5]) if quarters else "none"
        flags.append(Flag("warning", "ttm_unavailable",
                          f"Yahoo Finance does not provide four consecutive quarters (quarter ends available: {dates}), so trailing-12-month figures were not built; fiscal-year figures are used instead."))
    if analysis.ttm_end and (today - analysis.ttm_end) > timedelta(days=STALE_DAYS):
        flags.append(Flag("warning", "stale_data", f"The latest quarter in the data ended {analysis.ttm_end}; it may be out of date."))

    headline = {name: m.value for name, m in fundamentals.metrics.items()}
    # Net income: statements vs Yahoo's headline.
    income = ttm["income"]
    info_income = headline.get("net_income_ttm")
    if income and info_income is not None and info_income != 0:
        gap = abs(income[1] - float(info_income)) / abs(float(info_income))
        if gap > TTM_MISMATCH:
            flags.append(Flag("warning", "net_income_mismatch",
                              f"Statement net income for the last four quarters ({format_amount(income[1], currency)}) differs from Yahoo's headline figure ({format_amount(float(info_income), currency)})."))
    revenue = ttm["revenue"]
    info_revenue = headline.get("revenue_ttm")
    if revenue and info_revenue is not None and float(info_revenue) != 0:
        if abs(revenue[1] - float(info_revenue)) / abs(float(info_revenue)) > TTM_MISMATCH:
            flags.append(Flag("warning", "revenue_mismatch",
                              f"Statement revenue for the last four quarters ({format_amount(revenue[1], currency)}) differs from Yahoo's headline figure ({format_amount(float(info_revenue), currency)})."))
    # Free cash flow: derived vs Yahoo headline.
    info_fcf = headline.get("free_cash_flow_ttm")
    fcf = ttm["fcf"]
    if not financial and fcf is not None and info_fcf is not None:
        info_fcf = float(info_fcf)
        gap = abs(fcf - info_fcf) / max(abs(fcf), 1.0)
        if (fcf >= 0) != (info_fcf >= 0) or gap > HEADLINE_MISMATCH:
            flags.append(Flag("warning", "free_cash_flow_mismatch",
                              f"Yahoo's headline free cash flow ({format_amount(info_fcf, currency)}) disagrees with operating cash flow minus capital expenditure from its own statements ({format_amount(fcf, currency)}). The statement-derived value is used; the definitions may differ (e.g. lease payments)."))
    # Unusually high margins and profit that is mostly non-operating.
    margin = ttm["net_margin"]
    if not financial and margin is not None and margin > MARGIN_SUSPICIOUS:
        flags.append(Flag("warning", "unusually_high_margin",
                          f"Net margin of {margin * 100:.0f}% is unusually high; check for one-off or non-operating gains before reading it as operating profitability."))
    other = _ttm_of(statements, "Other Income Expense")
    pretax = _ttm_of(statements, "Pretax Income")
    if not financial and other is not None and pretax is not None and pretax > 0 and other / pretax > NON_OPERATING_SHARE:
        gains = _ttm_of(statements, "Gain On Sale Of Security")
        detail = f", of which securities gains {format_amount(gains, currency)}" if gains else ""
        flags.append(Flag("warning", "non_operating_gains",
                          f"Non-operating income of {format_amount(other, currency)} is {other / pretax * 100:.0f}% of pretax income over the last four quarters{detail}. Net income, earnings growth and P/E are inflated by items unrelated to the core business."))
    if fcf is not None and fcf < 0 and margin is not None and margin > 0.10 and not financial:
        flags.append(Flag("warning", "negative_fcf_despite_profit",
                          "Free cash flow is negative although the company is profitable; see capital expenditure and working capital."))


def _ttm_of(statements: CompanyStatements, label: str) -> float | None:
    result = _ttm(statements.quarterly.get(label, {}))
    return result[1] if result else None


def _developments(
    analysis: FinancialAnalysis, *, fcf_ttm, fcf_fy, capex_ttm, capex0, op_margin_ttm, op_margin_fy, financial, ocf_ttm=None,
) -> None:
    out, currency = analysis.developments, analysis.currency
    if not financial:
        if fcf_ttm is not None and fcf_fy is not None and (fcf_ttm < 0 <= fcf_fy or (fcf_fy > 0 and fcf_ttm < 0.5 * fcf_fy)):
            out.append(Development(
                "free_cash_flow_deterioration",
                f"Free cash flow fell from {format_amount(fcf_fy, currency)} (last fiscal year) to {format_amount(fcf_ttm, currency)} (last four quarters).",
                "capital expenditures and free cash flow",
                ("capital expenditures", "data centers", "AI infrastructure", "working capital", "tax payments", "acquisitions")))
        if capex_ttm and capex0 and abs(capex0[1]) > 0 and abs(capex_ttm[1]) > CAPEX_SURGE * abs(capex0[1]):
            out.append(Development(
                "capital_expenditure_surge",
                f"Capital expenditure rose to {format_amount(abs(capex_ttm[1]), currency)} over the last four quarters from {format_amount(abs(capex0[1]), currency)} in the last fiscal year.",
                "capital expenditure increase and investment plans",
                ("capacity expansion", "data centers", "new facilities", "acquisitions", "technology investment")))
        figure = analysis.figure("net_debt_to_ebitda_ttm")
        if figure and figure.value is not None and figure.value > LEVERAGE_HIGH:
            out.append(Development("high_leverage", f"Net debt is {figure.display} EBITDA.", "debt and leverage",
                                   ("acquisitions", "share buybacks", "capital expenditure", "refinancing")))
        if op_margin_ttm is not None and op_margin_fy is not None and abs(op_margin_ttm - op_margin_fy) >= MARGIN_SHIFT:
            out.append(Development(
                "operating_margin_shift",
                f"Operating margin moved from {op_margin_fy * 100:.1f}% (last fiscal year) to {op_margin_ttm * 100:.1f}% (last four quarters).",
                "operating margin change", ("pricing", "cost inflation", "product mix", "restructuring", "currency effects")))
        if capex_ttm and ocf_ttm and ocf_ttm[1] > 0 and abs(capex_ttm[1]) / ocf_ttm[1] >= CAPEX_OCF_HIGH \
                and not any(d.code == "capital_expenditure_surge" for d in out):
            out.append(Development(
                "capex_high_relative_to_operating_cash_flow",
                f"Capital expenditure ({format_amount(abs(capex_ttm[1]), currency)}) absorbs {abs(capex_ttm[1]) / ocf_ttm[1] * 100:.0f}% of operating cash flow ({format_amount(ocf_ttm[1], currency)}) over the last four quarters.",
                "capital expenditure and investment plans",
                ("capacity expansion", "data centers", "new facilities", "acquisitions", "technology investment")))
    nm, om = analysis.figure("net_margin_ttm"), analysis.figure("operating_margin_ttm")
    if not financial and nm and om and nm.value is not None and om.value is not None and om.value - nm.value >= 0.12:
        out.append(Development(
            "net_margin_far_below_operating_margin",
            f"Net margin ({nm.display}) is far below operating margin ({om.display}) over {nm.basis.removeprefix('trailing 12 months ending ')}: "
            "profit is lost below the operating line.",
            "net financial items, tax and one-off items below operating profit",
            ("interest expense", "higher tax", "financial items", "minority interests", "discontinued operations", "impairment")))
    ni_growth = [f for f in (analysis.figure("net_income_growth_fy"), analysis.figure("net_income_growth_latest_quarter_yoy"))
                 if f and f.value is not None and f.value <= NET_INCOME_DECLINE]
    if ni_growth:
        worst = min(ni_growth, key=lambda f: f.value)
        out.append(Development(
            "net_income_decline",
            f"Net income fell {abs(worst.value) * 100:.0f}% ({worst.basis}).",
            "net income decline",
            ("restructuring costs", "impairment", "currency effects", "input cost inflation", "divestments", "higher tax", "lower volumes or prices",
             "financial items", "non-operating items"),
            research_period=(f"full year {analysis.fiscal_year_end.year}" if worst.name.endswith("_fy") and analysis.fiscal_year_end else "")))
    pe = analysis.figure("trailing_pe")
    if pe and pe.value is not None and not financial and (0 < pe.value <= PE_LOW or pe.value >= PE_HIGH):
        low = pe.value <= PE_LOW
        out.append(Development(
            "low_valuation" if low else "high_valuation",
            f"Trailing P/E of {pe.display} is {'low' if low else 'high'}; a multiple alone does not say whether the shares are cheap or expensive.",
            "outlook, guidance and competitive position affecting valuation" if low else "growth outlook and drivers of the high valuation",
            ("lower growth expectations", "guidance cut", "competitive pressure", "pricing pressure", "regulatory or litigation risk", "one-off earnings")
            if low else ("strong growth outlook", "margin expansion", "new products", "market share gains", "one-off earnings depressing profit")))
    growth_fy, growth_q = analysis.figure("revenue_growth_fy"), analysis.figure("revenue_growth_latest_quarter_yoy")
    if growth_fy and growth_q and growth_fy.value is not None and growth_q.value is not None and abs(growth_q.value - growth_fy.value) >= GROWTH_SHIFT:
        out.append(Development(
            "revenue_growth_shift",
            f"Revenue growth moved from {growth_fy.display} (last fiscal year) to {growth_q.display} (latest quarter, year on year).",
            "revenue growth drivers", ("demand", "pricing", "acquisitions", "currency effects", "new products")))
    if any(f.code == "non_operating_gains" for f in analysis.flags):
        out.append(Development(
            "non_operating_gains",
            "Net income includes large non-operating gains.",
            "non-operating gains and investment income",
            ("gains on equity securities", "investment revaluation", "sale of investments", "one-off items")))


def period_alignment(analyses: Sequence[FinancialAnalysis]) -> dict[str, object]:
    """Are the companies' trailing periods compatible? Different or missing TTM ends mean
    cash flow, margins and P/E cover different 12 months and should not be set side by side."""
    periods = {
        a.provider_symbol: {"trailing_twelve_months_end": str(a.ttm_end) if a.ttm_end else None,
                            "latest_fiscal_year_end": str(a.fiscal_year_end) if a.fiscal_year_end else None,
                            "currency": a.currency}
        for a in analyses
    }
    ends = [a.ttm_end for a in analyses if a.ttm_end]
    notes = []
    missing = [a.provider_symbol for a in analyses if not a.ttm_end]
    if missing:
        notes.append(f"No trailing-12-month figures for {', '.join(missing)}: their fiscal-year figures cover an older period than the others' TTM; do not compare them directly.")
    if len(ends) > 1 and (max(ends) - min(ends)).days > 100:
        notes.append(f"Trailing periods end on different dates ({min(ends)} to {max(ends)}); the 12-month windows only partly overlap.")
    currencies = {a.currency for a in analyses if a.currency}
    if len(currencies) > 1:
        notes.append(f"Reporting currencies differ ({', '.join(sorted(currencies))}); compare ratios and growth rates, not absolute amounts.")
    return {"periods": periods, "comparable": not notes, "notes": notes}


def comparison_table(analyses: Sequence[FinancialAnalysis]) -> dict[str, object]:
    """Side-by-side ratios for a company and its peers.

    Only ratios are compared (they are currency-free); absolute amounts are not
    mixed across currencies. Metrics are skipped when a financial company is
    compared with a non-financial one.
    """
    metrics = (
        "revenue_growth_fy", "revenue_growth_latest_quarter_yoy", "operating_margin_ttm", "net_margin_ttm",
        "roe_ttm", "roic_fy", "fcf_margin_ttm", "net_debt_to_ebitda_ttm", "ev_to_ebitda_ttm",
        "price_to_sales_ttm", "fcf_yield_ttm", "price_to_book", "trailing_pe", "forward_pe",
    )
    profiles = {a.profile for a in analyses}
    notes = []
    if len(profiles) > 1:
        notes.append("Financial and non-financial companies are mixed; metrics that do not apply to both are left blank.")
    rows = []
    for name in metrics:
        values = {a.provider_symbol: a.figure(name) for a in analyses}
        if not any(values.values()):
            continue
        rows.append({
            "metric": name,
            "values": {
                symbol: ({"display": f.display, "basis": f.basis} if f else None)
                for symbol, f in values.items()
            },
        })
    return {
        "rows": rows,
        "periods": {a.provider_symbol: {"fiscal_year_end": str(a.fiscal_year_end), "ttm_end": str(a.ttm_end)} for a in analyses},
        "period_alignment": period_alignment(analyses),
        "notes": notes + ["Latest-quarter dates can differ between companies; compare with the periods shown."],
    }


def _history_table(analysis, annual, quarterly, revenue_a, income_a, op_a, ocf_a, capex_a, ttm_end,
                   revenue_ttm, income_ttm, op_ttm, fcf_ttm, capex_ttm, financial, currency) -> None:
    """Fiscal years side by side with the TTM column; missing cells stay empty, never filled in."""
    years = sorted({d for series in (revenue_a, income_a) for d in series}, reverse=True)[:4]
    if not years:
        return
    years.reverse()
    debt_a = _pick(annual, ("Total Debt",))
    cash_a = _pick(annual, CASH)
    columns = [f"FY {d.isoformat()}" for d in years]
    if ttm_end:
        columns.append(f"TTM {ttm_end.isoformat()}")

    def amount(v):
        return format_amount(v, currency) if v is not None else None

    def pct(num, den):
        return f"{num / den * 100:.1f}%" if num is not None and den else None

    def row(metric, fy_cells, ttm_cell):
        cells = [*fy_cells, *([ttm_cell] if ttm_end else [])]
        if any(c is not None for c in cells):
            rows.append({"metric": metric, "values": dict(zip(columns, cells))})

    rows: list[dict[str, object]] = []
    row("revenue", [amount(revenue_a.get(d)) for d in years], amount(revenue_ttm[1] if revenue_ttm else None))
    if not financial:
        row("operating_margin", [pct(op_a.get(d), revenue_a.get(d)) for d in years],
            pct(op_ttm[1] if op_ttm else None, revenue_ttm[1] if revenue_ttm else None))
    row("net_income", [amount(income_a.get(d)) for d in years], amount(income_ttm[1] if income_ttm else None))
    row("net_margin", [pct(income_a.get(d), revenue_a.get(d)) for d in years],
        pct(income_ttm[1] if income_ttm else None, revenue_ttm[1] if revenue_ttm else None))
    if not financial:
        fcf = lambda d: (ocf_a[d] - abs(capex_a[d])) if d in ocf_a and d in capex_a else None  # noqa: E731
        row("free_cash_flow", [amount(fcf(d)) for d in years], amount(fcf_ttm))
        row("capital_expenditure", [amount(abs(capex_a[d])) if d in capex_a else None for d in years],
            amount(abs(capex_ttm[1]) if capex_ttm else None))
        row("net_debt_negative_means_net_cash",
            [amount(debt_a[d] - cash_a[d]) if d in debt_a and d in cash_a else None for d in years], None)
    if rows:
        analysis.history_table = {
            "columns": columns,
            "rows": rows,
            "notes": [
                "Fiscal years come from Yahoo's annual statements (usually only the last four years); "
                "TTM is the last four reported quarters, so TTM and fiscal-year columns overlap.",
                "An empty value (null) means Yahoo does not provide it; nothing is estimated.",
                "Same reporting currency throughout; no conversion.",
            ],
        }
