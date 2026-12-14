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

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Mapping, Sequence

from ..data.financial_statements import CompanyStatements, Series
from ..data.fundamentals import CompanyFundamentals

# Thresholds for data-quality flags and notable developments.
MARGIN_SUSPICIOUS = 0.40  # non-financial net margin above this deserves a look
NON_OPERATING_SHARE = 0.20  # non-operating gains as share of pretax income
REVENUE_BASIS_RATIO = (0.5, 2.0)  # TTM / FY revenue outside this: different bases
HEADLINE_MISMATCH = 0.25  # Yahoo headline FCF vs statement-derived FCF
TTM_MISMATCH = 0.10  # statement TTM vs Yahoo headline TTM
CAPEX_SURGE = 1.40
GROWTH_SHIFT = 0.10
MARGIN_SHIFT = 0.03
LEVERAGE_HIGH = 3.0
STALE_DAYS = 200
CAPEX_OCF_HIGH = 0.60
NET_INCOME_DECLINE = -0.20
COMPARABLE_DAYS = 100

REVENUE = ("Total Revenue", "Operating Revenue")
NET_INCOME = ("Net Income", "Net Income Common Stockholders")
EBITDA = ("EBITDA", "Normalized EBITDA")
EBIT = ("EBIT", "Operating Income")
CASH = ("Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")
EQUITY = ("Stockholders Equity", "Common Stock Equity")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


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
    """An unusual change worth explaining with evidence."""

    code: str
    summary: str
    research_topic: str
    candidate_causes: tuple[str, ...]
    research_period: str = ""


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
    history_table: dict[str, object] | None = None
    non_operating: dict[str, object] | None = None
    flags: list[Flag] = field(default_factory=list)
    developments: list[Development] = field(default_factory=list)
    profit_bridge: dict[str, object] | None = None
    comparability_notes: list[str] = field(default_factory=list)

    def figure(self, name: str) -> Figure | None:
        return next((f for group in self.groups.values() for f in group if f.name == name), None)


def format_amount(value: float, currency: str | None) -> str:
    """Format an amount with its ISO currency code (e.g. 'SEK 176.2B'), never a symbol."""
    code = currency or "(currency not reported)"
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            return f"{'-' if value < 0 else ''}{code} {abs(value) / limit:,.1f}{suffix}"
    return f"{'-' if value < 0 else ''}{code} {abs(value):,.0f}"


def _pick(rows: Mapping[str, Series], aliases: Sequence[str]) -> Series:
    for alias in aliases:
        if rows.get(alias):
            return rows[alias]
    return {}


def _recent(series: Series, count: int) -> list[tuple[date, float]]:
    return sorted(series.items(), reverse=True)[:count]


def _fy(series: Series, index: int = 0) -> tuple[date, float] | None:
    items = _recent(series, index + 1)
    return items[index] if len(items) > index else None


def _ttm(series: Series) -> tuple[date, float] | None:
    """Sum of the latest four quarters, only if they are consecutive."""
    latest = _recent(series, 4)
    if len(latest) < 4:
        return None
    if any(not 60 <= (newer - older).days <= 125 for (newer, _), (older, _) in zip(latest, latest[1:])):
        return None
    return latest[0][0], sum(value for _, value in latest)


def _ttm_prior(series: Series) -> tuple[date, float] | None:
    """Sum of the four quarters preceding the latest TTM (requires 8 consecutive quarters)."""
    latest = _recent(series, 8)
    if len(latest) < 8:
        return None
    if any(not 60 <= (newer - older).days <= 125 for (newer, _), (older, _) in zip(latest, latest[1:])):
        return None
    if abs((latest[0][0] - latest[4][0]).days - 365) > 20:
        return None
    return latest[4][0], sum(value for _, value in latest[4:])


def _ttm_of(statements: CompanyStatements, label: str) -> float | None:
    result = _ttm(statements.quarterly.get(label, {}))
    return result[1] if result else None


def _balance(statements: CompanyStatements, aliases: Sequence[str]) -> tuple[date, float] | None:
    for rows in (statements.quarterly, statements.annual):
        latest = _recent(_pick(rows, aliases), 1)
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
    if new is None or old is None or old <= 0:
        return None
    return new / old - 1


def _fcf(ocf: tuple[date, float] | None, capex: tuple[date, float] | None, *, match_date: bool = False) -> float | None:
    if not (ocf and capex):
        return None
    if match_date and ocf[0] != capex[0]:
        return None
    return ocf[1] - abs(capex[1])


class _Builder:
    def __init__(self, analysis: FinancialAnalysis) -> None:
        self.analysis = analysis

    def add(
        self,
        group: str,
        name: str,
        value: float | None,
        unit: str,
        basis: str,
        note: str | None = None,
        currency: str | None = None,
        optional: bool = False,
    ) -> None:
        if value is None:
            if not optional:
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
    equity_a = _pick(annual, EQUITY)
    op_a, op_q = _pick(annual, ("Operating Income",)), _pick(quarterly, ("Operating Income",))
    ocf_a, ocf_q = _pick(annual, ("Operating Cash Flow",)), _pick(quarterly, ("Operating Cash Flow",))
    capex_a, capex_q = _pick(annual, ("Capital Expenditure",)), _pick(quarterly, ("Capital Expenditure",))

    revenue_ttm, income_ttm, op_ttm = _ttm(revenue_q), _ttm(income_q), _ttm(op_q)
    ocf_ttm, capex_ttm = _ttm(ocf_q), _ttm(capex_q)
    last_fy_revenue = _recent(revenue_a, 1)
    revenue_basis_mismatch = bool(
        last_fy_revenue
        and revenue_ttm
        and last_fy_revenue[0][1] > 0
        and not REVENUE_BASIS_RATIO[0] <= revenue_ttm[1] / last_fy_revenue[0][1] <= REVENUE_BASIS_RATIO[1]
    )
    if revenue_basis_mismatch:
        revenue_a = {}

    ttm_end = (revenue_ttm or income_ttm or (None, None))[0]
    fy_end = _fy(income_a or revenue_a)
    analysis = FinancialAnalysis(
        provider_symbol=fundamentals.provider_symbol,
        company_name=fundamentals.company_name,
        sector=fundamentals.sector,
        industry=fundamentals.industry,
        profile="financial" if financial else "standard",
        currency=currency,
        fiscal_year_end=fy_end[0] if fy_end else None,
        ttm_end=ttm_end,
    )
    build = _Builder(analysis)
    ttm_basis = f"trailing 12 months ending {ttm_end}"
    fy_basis = lambda d: f"fiscal year ending {d}"  # noqa: E731
    fy_vs = lambda pair: f"fiscal year ending {pair[0]} vs prior fiscal year" if pair else ""  # noqa: E731

    rev0, rev1, rev3 = _fy(revenue_a), _fy(revenue_a, 1), _fy(revenue_a, 3)
    ni0, ni1 = _fy(income_a), _fy(income_a, 1)
    op0, op1 = _fy(op_a), _fy(op_a, 1)
    ocf0, ocf1 = _fy(ocf_a), _fy(ocf_a, 1)
    capex0, capex1 = _fy(capex_a), _fy(capex_a, 1)
    fcf_ttm = _fcf(ocf_ttm, capex_ttm)
    fcf_fy = _fcf(ocf0, capex0, match_date=True)
    fcf_fy_prior = _fcf(ocf1, capex1, match_date=True)

    # ---- growth -----------------------------------------------------------
    build.add("growth", "revenue_growth_fy", _growth(rev0[1], rev1[1]) if rev0 and rev1 else None, "percent", fy_vs(rev0))
    if rev0 and rev3 and rev3[1] > 0 and rev0[1] > 0:
        build.add(
            "growth", "revenue_cagr_3y", (rev0[1] / rev3[1]) ** (1 / 3) - 1, "percent",
            f"compound annual growth, fiscal years ending {rev3[0]} to {rev0[0]}",
        )
    for name, q_series in (("revenue_growth_latest_quarter_yoy", revenue_q), ("net_income_growth_latest_quarter_yoy", income_q)):
        latest_q = _recent(q_series, 1)
        if latest_q:
            end, val = latest_q[0]
            build.add(
                "growth", name, _growth(val, _same_quarter_last_year(q_series, end)), "percent",
                f"quarter ending {end} vs same quarter a year earlier",
            )
    if ni0 and ni1:
        build.add("growth", "net_income_growth_fy", _growth(ni0[1], ni1[1]), "percent", fy_vs(ni0))

    # Comparable-period TTM and FY growth (never compares FY vs TTM).
    rev_prior, income_prior, op_prior = _ttm_prior(revenue_q), _ttm_prior(income_q), _ttm_prior(op_q)
    ocf_prior, capex_prior = _ttm_prior(ocf_q), _ttm_prior(capex_q)
    fcf_prior = _fcf(ocf_prior, capex_prior)
    prior_end = (rev_prior or income_prior or (None,))[0]
    prior_basis = f"{ttm_basis} vs the previous-year TTM ending {prior_end}"

    ttm_growth_items: list[tuple[str, float | None, float | None, str | None]] = [
        ("revenue_growth_ttm_yoy", revenue_ttm[1] if revenue_ttm else None, rev_prior[1] if rev_prior else None, None),
        ("net_income_growth_ttm_yoy", income_ttm[1] if income_ttm else None, income_prior[1] if income_prior else None, None),
    ]
    if not financial:
        fcf_note = "not meaningful when the earlier period's free cash flow is zero or negative"
        ttm_growth_items.extend([
            ("operating_income_growth_ttm_yoy", op_ttm[1] if op_ttm else None, op_prior[1] if op_prior else None, None),
            ("operating_cash_flow_growth_ttm_yoy", ocf_ttm[1] if ocf_ttm else None, ocf_prior[1] if ocf_prior else None, None),
            ("capital_expenditure_growth_ttm_yoy", abs(capex_ttm[1]) if capex_ttm else None, abs(capex_prior[1]) if capex_prior else None, None),
            ("free_cash_flow_growth_ttm_yoy", fcf_ttm, fcf_prior, fcf_note),
        ])
        for name, cur_v, old_v, anchor, note in (
            ("operating_income_growth_fy", op0[1] if op0 else None, op1[1] if op1 else None, op0, None),
            ("operating_cash_flow_growth_fy", ocf0[1] if ocf0 else None, ocf1[1] if ocf1 else None, ocf0, None),
            ("capital_expenditure_growth_fy", abs(capex0[1]) if capex0 else None, abs(capex1[1]) if capex1 else None, capex0, None),
            ("free_cash_flow_growth_fy", fcf_fy, fcf_fy_prior, ocf0, fcf_note),
        ):
            build.add("growth", name, _growth(cur_v, old_v), "percent", fy_vs(anchor), note=note, optional=True)
    for name, cur_v, old_v, note in ttm_growth_items:
        build.add("growth", name, _growth(cur_v, old_v), "percent", prior_basis, note=note, optional=True)

    if ttm_end and not rev_prior and not income_prior:
        analysis.comparability_notes.append(
            "Growth versus the previous-year TTM is unavailable (fewer than 8 consecutive quarters); "
            "use fiscal-year vs prior-fiscal-year growth and never compare FY with TTM."
        )
    analysis.comparability_notes.append(
        "TTM (last four quarters) overlaps with the latest fiscal year, so a TTM-vs-FY difference is not a growth rate."
    )

    # ---- profitability ----------------------------------------------------
    op_margin_fy = _ratio(op0[1], rev0[1]) if op0 and rev0 and op0[0] == rev0[0] else None
    op_margin_ttm = _ratio(op_ttm[1], revenue_ttm[1]) if op_ttm and revenue_ttm else None
    net_margin_fy = _ratio(ni0[1], rev0[1]) if ni0 and rev0 and ni0[0] == rev0[0] else None
    net_margin_ttm = _ratio(income_ttm[1], revenue_ttm[1]) if income_ttm and revenue_ttm else None
    if not financial:
        build.add("profitability", "operating_margin_fy", op_margin_fy, "percent", fy_basis(op0[0]) if op0 else "")
        build.add("profitability", "operating_margin_ttm", op_margin_ttm, "percent", ttm_basis)
    build.add("profitability", "net_margin_fy", net_margin_fy, "percent", fy_basis(ni0[0]) if ni0 else "")
    build.add("profitability", "net_margin_ttm", net_margin_ttm, "percent", ttm_basis)

    eq_latest = _balance(statements, EQUITY)
    eq0, eq1 = _fy(equity_a), _fy(equity_a, 1)
    if ni0 and eq0 and eq1 and eq0[1] > 0 and eq1[1] > 0:
        build.add("profitability", "roe_fy", ni0[1] / ((eq0[1] + eq1[1]) / 2), "percent", f"{fy_basis(ni0[0])}, net income / average equity")
    if income_ttm and eq_latest and eq_latest[1] > 0:
        build.add("profitability", "roe_ttm", income_ttm[1] / eq_latest[1], "percent", f"{ttm_basis}, net income / equity at {eq_latest[0]}")
    if not financial and op0:
        pretax0, tax0 = _fy(_pick(annual, ("Pretax Income",))), _fy(_pick(annual, ("Tax Provision",)))
        cap0, cap1 = _fy(_pick(annual, ("Invested Capital",))), _fy(_pick(annual, ("Invested Capital",)), 1)
        if pretax0 and tax0 and pretax0[1] > 0 and cap0 and cap0[1] > 0:
            tax_rate = min(max(tax0[1] / pretax0[1], 0.0), 0.5)
            capital = (cap0[1] + cap1[1]) / 2 if cap1 and cap1[1] > 0 else cap0[1]
            build.add(
                "profitability", "roic_fy", op0[1] * (1 - tax_rate) / capital, "percent",
                f"{fy_basis(op0[0])}, operating income after tax / invested capital",
                note=f"tax rate {tax_rate * 100:.1f}% = tax provision / pretax income",
            )
        else:
            analysis.unavailable.append("roic_fy")

    # ---- cash flow & financial health (or bank-specific metrics) ----------
    debt = _balance(statements, ("Total Debt",))
    cash = _balance(statements, CASH)
    ebitda_ttm = _ttm(_pick(quarterly, EBITDA))
    if not financial:
        if ocf_ttm:
            build.add("cash_flow", "operating_cash_flow_ttm", ocf_ttm[1], "amount", ttm_basis, currency=currency)
        if capex_ttm:
            build.add("cash_flow", "capital_expenditure_ttm", abs(capex_ttm[1]), "amount", ttm_basis, currency=currency)
        build.add("cash_flow", "free_cash_flow_ttm", fcf_ttm, "amount", ttm_basis, note="operating cash flow minus capital expenditure", currency=currency)
        build.add("cash_flow", "free_cash_flow_fy", fcf_fy, "amount", fy_basis(ocf0[0]) if ocf0 else "", note="operating cash flow minus capital expenditure", currency=currency)
        if capex0:
            build.add("cash_flow", "capital_expenditure_fy", abs(capex0[1]), "amount", fy_basis(capex0[0]), currency=currency)
        build.add("cash_flow", "fcf_margin_ttm", _ratio(fcf_ttm, revenue_ttm[1] if revenue_ttm else None), "percent", ttm_basis)
        build.add("cash_flow", "capex_to_revenue_ttm", _ratio(abs(capex_ttm[1]) if capex_ttm else None, revenue_ttm[1] if revenue_ttm else None), "percent", ttm_basis)
        build.add("cash_flow", "fcf_conversion_ttm", _ratio(fcf_ttm, income_ttm[1] if income_ttm else None), "multiple", f"{ttm_basis}, free cash flow / net income")

        net_debt = debt[1] - cash[1] if debt and cash else None
        if cash:
            build.add("financial_health", "cash_and_short_term_investments", cash[1], "amount", f"balance sheet at {cash[0]}", currency=currency)
        if debt:
            build.add("financial_health", "total_debt", debt[1], "amount", f"balance sheet at {debt[0]}", currency=currency)
        build.add("financial_health", "net_debt", net_debt, "amount", f"balance sheet at {debt[0] if debt else '?'}", note="negative means net cash", currency=currency)
        build.add("financial_health", "net_debt_to_ebitda_ttm", _ratio(net_debt, ebitda_ttm[1] if ebitda_ttm and ebitda_ttm[1] > 0 else None), "multiple", ttm_basis)
        ebit0, interest0 = _fy(_pick(annual, EBIT)), _fy(_pick(annual, ("Interest Expense",)))
        if ebit0 and interest0 and interest0[1] > 0:
            build.add("financial_health", "interest_coverage_fy", ebit0[1] / interest0[1], "multiple", f"{fy_basis(ebit0[0])}, EBIT / interest expense")
        ca, cl = _balance(statements, ("Current Assets",)), _balance(statements, ("Current Liabilities",))
        if ca and cl:
            build.add("financial_health", "current_ratio", _ratio(ca[1], cl[1]), "multiple", f"balance sheet at {ca[0]}")
    else:
        nii_a = _pick(annual, ("Net Interest Income",))
        n0, n1 = _fy(nii_a), _fy(nii_a, 1)
        if n0 and n1:
            build.add("growth", "net_interest_income_growth_fy", _growth(n0[1], n1[1]), "percent", fy_vs(n0))
        tbv = _balance(statements, ("Tangible Book Value",))
        if income_ttm and tbv and tbv[1] > 0:
            build.add(
                "profitability", "rotce_approx_ttm", income_ttm[1] / tbv[1], "percent",
                f"{ttm_basis}, net income / tangible book value at {tbv[0]}",
                note="approximation from Yahoo data, not the bank's reported ROTCE",
            )
        analysis.unavailable.extend(["cet1_ratio", "net_interest_margin", "reported_rotce"])

    # ---- valuation --------------------------------------------------------
    metrics = fundamentals.metrics
    market_cap = float(metrics["market_cap"].value) if "market_cap" in metrics and metrics["market_cap"].value is not None else None
    currency_ok = bool(fundamentals.quote_currency and currency and fundamentals.quote_currency == currency)
    for name, basis in (("trailing_pe", "trailing 12 months earnings"), ("forward_pe", "forward analyst estimate")):
        metric = metrics.get(name)
        build.add("valuation", name, float(metric.value) if metric and metric.value is not None else None, "multiple", basis)
    if market_cap is not None and currency_ok:
        build.add("valuation", "price_to_sales_ttm", _ratio(market_cap, revenue_ttm[1] if revenue_ttm else None), "multiple", f"market cap / revenue, {ttm_basis}")
        if eq_latest and eq_latest[1] > 0:
            build.add("valuation", "price_to_book", market_cap / eq_latest[1], "multiple", f"market cap / equity at {eq_latest[0]}")
        if financial:
            tbv = _balance(statements, ("Tangible Book Value",))
            if tbv and tbv[1] > 0:
                build.add("valuation", "price_to_tangible_book", market_cap / tbv[1], "multiple", f"market cap / tangible book value at {tbv[0]}")
        else:
            build.add("valuation", "fcf_yield_ttm", _ratio(fcf_ttm, market_cap), "percent", f"{ttm_basis} free cash flow / market cap")
            if debt and cash and ebitda_ttm and ebitda_ttm[1] > 0:
                build.add(
                    "valuation", "ev_to_ebitda_ttm", (market_cap + debt[1] - cash[1]) / ebitda_ttm[1], "multiple",
                    f"(market cap + debt - cash) / EBITDA, {ttm_basis}",
                    note="enterprise value excludes minority-interest and lease adjustments",
                )
    elif market_cap is not None:
        analysis.unavailable.extend(["price_to_sales_ttm", "price_to_book", "fcf_yield_ttm", "ev_to_ebitda_ttm"])

    # ---- non-operating income, profit bridge, history, flags, developments -
    non_op_flag = _add_non_operating(
        analysis, build, statements, metrics,
        currency=currency, ttm_basis=ttm_basis, financial=financial,
        income_ttm=income_ttm[1] if income_ttm else None, fcf_ttm=fcf_ttm,
        market_cap=market_cap, currency_ok=currency_ok,
    )
    analysis.profit_bridge = _profit_bridge(statements, currency)
    analysis.history_table = _history_table(
        annual, revenue_a, income_a, op_a, ocf_a, capex_a,
        ttm_end, revenue_ttm, income_ttm, op_ttm, fcf_ttm, capex_ttm, financial, currency,
    )
    _quality_flags(
        analysis, fundamentals, statements, today=today, non_op_flag=non_op_flag,
        revenue=revenue_ttm, income=income_ttm, fcf=fcf_ttm, net_margin=net_margin_ttm,
        currency_ok=currency_ok, revenue_basis_mismatch=revenue_basis_mismatch,
        fy_revenue=last_fy_revenue[0] if last_fy_revenue else None,
    )
    op_margin_prior = _ratio(op_prior[1], rev_prior[1]) if op_prior and rev_prior else None
    op_margin_fy_prior = _ratio(op1[1], rev1[1]) if op1 and rev1 and op1[0] == rev1[0] else None
    _developments(
        analysis,
        fcf_ttm=fcf_ttm, fcf_prior=fcf_prior, fcf_fy=fcf_fy, fcf_fy_prior=fcf_fy_prior,
        capex_ttm=capex_ttm, capex_prior=capex_prior, capex0=capex0, capex1=capex1,
        op_margin_ttm=op_margin_ttm, op_margin_prior=op_margin_prior,
        op_margin_fy=op_margin_fy, op_margin_fy_prior=op_margin_fy_prior,
        ttm_prior_end=prior_end, financial=financial, ocf_ttm=ocf_ttm,
    )
    return analysis


def _add_non_operating(
    analysis: FinancialAnalysis,
    build: _Builder,
    statements: CompanyStatements,
    metrics: Mapping,
    *,
    currency: str | None,
    ttm_basis: str,
    financial: bool,
    income_ttm: float | None,
    fcf_ttm: float | None,
    market_cap: float | None,
    currency_ok: bool,
) -> Flag | None:
    """Detect material non-operating gains once and derive approximate adjusted P/E and FCF conversion."""
    other = _ttm_of(statements, "Other Income Expense")
    pretax = _ttm_of(statements, "Pretax Income")
    if financial or other is None or not pretax or pretax <= 0 or other / pretax <= NON_OPERATING_SHARE:
        return None
    tax = _ttm_of(statements, "Tax Provision")
    rate = min(max(tax / pretax, 0.0), 0.5) if tax is not None else None
    gains = _ttm_of(statements, "Gain On Sale Of Security")
    non_op: dict[str, object] = {
        "period": ttm_basis,
        "non_operating_income": format_amount(other, currency),
        "share_of_pretax_income": f"{other / pretax * 100:.0f}%",
        "securities_gains_line": format_amount(gains, currency) if gains is not None else "not reported by Yahoo",
        "composition_note": (
            "Yahoo does not say what these gains consist of (e.g. unrealised revaluations vs realised sales); "
            "verify in the company's filings."
        ),
    }
    if income_ttm is not None and rate is not None:
        core_income = income_ttm - other * (1 - rate)
        non_op["net_income_excluding_non_operating_approx"] = format_amount(core_income, currency)
        if fcf_ttm is not None and core_income > 0:
            non_op["fcf_conversion_excluding_non_operating_approx"] = f"{fcf_ttm / core_income:.2f}x"
        if market_cap is not None and currency_ok:
            reported_pe = metrics.get("trailing_pe")
            if reported_pe is not None and reported_pe.value is not None:
                non_op["reported_trailing_pe"] = f"{float(reported_pe.value):.1f}x"
            non_op["adjusted_pe_method"] = (
                f"Adjusted P/E = market cap {format_amount(market_cap, currency)} / (net income "
                f"{format_amount(income_ttm, currency)} - non-operating income {format_amount(other, currency)} "
                f"x (1 - tax rate {rate * 100:.1f}%)) = {format_amount(core_income, currency)}, {ttm_basis}. "
                "APPROXIMATION: assumes gains are taxed at the company's average rate."
            )
            if core_income > 0:
                build.add(
                    "valuation", "trailing_pe_excluding_non_operating_approx", market_cap / core_income, "multiple",
                    f"market cap / (net income - after-tax non-operating income), {ttm_basis}",
                    note=f"approximation; tax rate {rate * 100:.1f}%; compare with reported trailing P/E",
                )
    analysis.non_operating = non_op
    detail = f", of which securities gains {format_amount(gains, currency)}" if gains else ""
    return Flag(
        "warning", "non_operating_gains",
        f"Non-operating income of {format_amount(other, currency)} is {other / pretax * 100:.0f}% of pretax income "
        f"over the last four quarters{detail}. Net income, earnings growth and P/E are inflated by non-core items.",
    )


def _quality_flags(
    analysis: FinancialAnalysis,
    fundamentals: CompanyFundamentals,
    statements: CompanyStatements,
    *,
    today: date,
    non_op_flag: Flag | None,
    revenue: tuple[date, float] | None,
    income: tuple[date, float] | None,
    fcf: float | None,
    net_margin: float | None,
    currency_ok: bool,
    revenue_basis_mismatch: bool,
    fy_revenue: tuple[date, float] | None,
) -> None:
    flags = analysis.flags
    currency = analysis.currency
    financial = analysis.profile == "financial"
    for warning in statements.warnings:
        flags.append(Flag("info", "provider_warning", warning))
    if not currency_ok:
        flags.append(Flag(
            "warning", "currency_mismatch",
            f"Share price currency ({fundamentals.quote_currency}) and reporting currency ({currency}) "
            "differ or are unknown, so market-cap-based valuation ratios were not calculated.",
        ))
    if revenue_basis_mismatch and fy_revenue and revenue:
        flags.append(Flag(
            "warning", "revenue_basis_mismatch",
            f"Yahoo's annual revenue for the fiscal year ending {fy_revenue[0]} ({format_amount(fy_revenue[1], currency)}) "
            f"is inconsistent with TTM revenue ({format_amount(revenue[1], currency)}); fiscal-year revenue ratios were skipped.",
        ))
    if revenue is None and income is None:
        quarters = sorted(
            (statements.quarterly.get(label) or {} for label in REVENUE if statements.quarterly.get(label)),
            key=len, reverse=True,
        )
        dates = ", ".join(str(d) for d in sorted(quarters[0], reverse=True)[:5]) if quarters else "none"
        fy_part = f" (ending {analysis.fiscal_year_end})" if analysis.fiscal_year_end else ""
        flags.append(Flag(
            "warning", "ttm_unavailable",
            f"Yahoo Finance does not provide four consecutive quarters (available: {dates}); fiscal-year figures{fy_part} are used instead.",
        ))
    if analysis.ttm_end and (today - analysis.ttm_end) > timedelta(days=STALE_DAYS):
        flags.append(Flag("warning", "stale_data", f"The latest quarter ended {analysis.ttm_end}; data may be out of date."))

    info_mrq = next((m.period_end for m in fundamentals.metrics.values() if m.period_end is not None), None)
    if analysis.ttm_end and info_mrq and (info_mrq - analysis.ttm_end) > timedelta(days=15):
        flags.append(Flag(
            "warning",
            "statements_lag_latest_quarter",
            f"Yahoo Finance's quarterly statements end {analysis.ttm_end}, but Yahoo's headline summary indicates a newer quarter "
            f"ending {info_mrq} has been reported. Statement-based figures do not yet include that quarter.",
        ))

    headline = {name: m.value for name, m in fundamentals.metrics.items()}
    for code, label, stmt_pair, metric_key in (
        ("net_income_mismatch", "Statement net income", income, "net_income_ttm"),
        ("revenue_mismatch", "Statement revenue", revenue, "revenue_ttm"),
    ):
        info_val = headline.get(metric_key)
        if stmt_pair and info_val is not None and float(info_val) != 0:
            if abs(stmt_pair[1] - float(info_val)) / abs(float(info_val)) > TTM_MISMATCH:
                flags.append(Flag(
                    "warning", code,
                    f"{label} for the last four quarters ({format_amount(stmt_pair[1], currency)}) "
                    f"differs from Yahoo's headline figure ({format_amount(float(info_val), currency)}).",
                ))
    info_fcf = headline.get("free_cash_flow_ttm")
    if not financial and fcf is not None and info_fcf is not None:
        info_fcf_f = float(info_fcf)
        gap = abs(fcf - info_fcf_f) / max(abs(fcf), 1.0)
        if (fcf >= 0) != (info_fcf_f >= 0) or gap > HEADLINE_MISMATCH:
            flags.append(Flag(
                "warning", "free_cash_flow_mismatch",
                f"Yahoo's headline free cash flow ({format_amount(info_fcf_f, currency)}) disagrees with statement OCF minus CapEx "
                f"({format_amount(fcf, currency)}). The statement-derived value is used.",
            ))
    if not financial and net_margin is not None and net_margin > MARGIN_SUSPICIOUS:
        flags.append(Flag(
            "warning", "unusually_high_margin",
            f"Net margin of {net_margin * 100:.0f}% is unusually high; check for one-off or non-operating gains.",
        ))
    if non_op_flag is not None:
        flags.append(non_op_flag)
    if not financial and fcf is not None and fcf < 0 and net_margin is not None and net_margin > 0.10:
        flags.append(Flag(
            "warning", "negative_fcf_despite_profit",
            "Free cash flow is negative although the company is profitable; see capital expenditure and working capital.",
        ))


def _developments(
    analysis: FinancialAnalysis,
    *,
    fcf_ttm, fcf_prior, fcf_fy, fcf_fy_prior,
    capex_ttm, capex_prior, capex0, capex1,
    op_margin_ttm, op_margin_prior, op_margin_fy, op_margin_fy_prior,
    ttm_prior_end, financial, ocf_ttm=None,
) -> None:
    """Notable changes measured strictly between comparable periods (TTM vs prior TTM or FY vs prior FY)."""
    out, currency = analysis.developments, analysis.currency
    ttm_label = f"last four quarters, TTM ending {analysis.ttm_end}"
    prior_label = f"previous-year TTM ending {ttm_prior_end}"
    fy_label = f"fiscal year ending {analysis.fiscal_year_end}"
    fy_research = f"full year {analysis.fiscal_year_end.year}" if analysis.fiscal_year_end else ""

    if not financial:
        for now, before, now_label, before_label, period in (
            (fcf_ttm, fcf_prior, ttm_label, prior_label, ""),
            (fcf_fy, fcf_fy_prior, fy_label, "prior fiscal year", fy_research),
        ):
            if now is not None and before is not None and (now < 0 <= before or (before > 0 and now < 0.5 * before)):
                out.append(Development(
                    "free_cash_flow_deterioration",
                    f"Free cash flow fell from {format_amount(before, currency)} ({before_label}) to {format_amount(now, currency)} ({now_label}).",
                    "capital expenditures and free cash flow",
                    ("capital expenditures", "data centers", "working capital", "tax payments", "acquisitions"),
                    research_period=period,
                ))
                break
        for now, before, now_label, before_label, period in (
            (capex_ttm and abs(capex_ttm[1]), capex_prior and abs(capex_prior[1]), ttm_label, prior_label, ""),
            (capex0 and abs(capex0[1]), capex1 and abs(capex1[1]), fy_label, "prior fiscal year", fy_research),
        ):
            if now and before and now > CAPEX_SURGE * before:
                out.append(Development(
                    "capital_expenditure_surge",
                    f"Capital expenditure rose to {format_amount(now, currency)} ({now_label}) from {format_amount(before, currency)} ({before_label}).",
                    "capital expenditure increase and investment plans",
                    ("capacity expansion", "data centers", "new facilities", "acquisitions", "technology investment"),
                    research_period=period,
                ))
                break
        if capex_ttm and ocf_ttm and ocf_ttm[1] > 0 and abs(capex_ttm[1]) / ocf_ttm[1] >= CAPEX_OCF_HIGH \
                and not any(d.code == "capital_expenditure_surge" for d in out):
            out.append(Development(
                "capex_high_relative_to_operating_cash_flow",
                f"Capital expenditure ({format_amount(abs(capex_ttm[1]), currency)}) absorbs "
                f"{abs(capex_ttm[1]) / ocf_ttm[1] * 100:.0f}% of operating cash flow ({format_amount(ocf_ttm[1], currency)}) over TTM.",
                "capital expenditure and investment plans",
                ("capacity expansion", "data centers", "new facilities", "acquisitions", "technology investment"),
            ))
        lev = analysis.figure("net_debt_to_ebitda_ttm")
        if lev and lev.value is not None and lev.value > LEVERAGE_HIGH:
            out.append(Development(
                "high_leverage", f"Net debt is {lev.display} EBITDA.", "debt and leverage",
                ("acquisitions", "share buybacks", "capital expenditure", "refinancing"),
            ))
        for now, before, now_label, before_label in (
            (op_margin_ttm, op_margin_prior, ttm_label, prior_label),
            (op_margin_fy, op_margin_fy_prior, fy_label, "prior fiscal year"),
        ):
            if now is not None and before is not None and abs(now - before) >= MARGIN_SHIFT:
                out.append(Development(
                    "operating_margin_shift",
                    f"Operating margin moved from {before * 100:.1f}% ({before_label}) to {now * 100:.1f}% ({now_label}).",
                    "operating margin change", ("pricing", "cost inflation", "product mix", "restructuring", "currency effects"),
                ))
                break
        nm, om = analysis.figure("net_margin_ttm"), analysis.figure("operating_margin_ttm")
        if nm and om and nm.value is not None and om.value is not None and om.value - nm.value >= 0.12:
            out.append(Development(
                "net_margin_far_below_operating_margin",
                f"Net margin ({nm.display}) is far below operating margin ({om.display}) over "
                f"{nm.basis.removeprefix('trailing 12 months ending ')}: profit is lost below the operating line.",
                "net financial items, tax and items below operating profit",
                ("interest expense", "higher tax", "financial items", "minority interests", "discontinued operations", "impairment"),
            ))

    ni_declines = [
        f for f in (analysis.figure("net_income_growth_fy"), analysis.figure("net_income_growth_latest_quarter_yoy"))
        if f and f.value is not None and f.value <= NET_INCOME_DECLINE
    ]
    if ni_declines:
        worst = min(ni_declines, key=lambda f: f.value)
        out.append(Development(
            "net_income_decline",
            f"Net income fell {abs(worst.value) * 100:.0f}% ({worst.basis}).",
            "net income decline",
            ("restructuring costs", "impairment", "currency effects", "cost inflation", "higher tax",
             "non-controlling interests", "discontinued operations"),
            research_period=fy_research if worst.name.endswith("_fy") else "",
        ))
    growth_fy, growth_q = analysis.figure("revenue_growth_fy"), analysis.figure("revenue_growth_latest_quarter_yoy")
    if growth_fy and growth_q and growth_fy.value is not None and growth_q.value is not None and abs(growth_q.value - growth_fy.value) >= GROWTH_SHIFT:
        out.append(Development(
            "revenue_growth_shift",
            f"Revenue growth moved from {growth_fy.display} (last fiscal year) to {growth_q.display} (latest quarter, YoY).",
            "revenue growth drivers", ("demand", "pricing", "acquisitions", "currency effects", "new products"),
        ))
    if any(f.code == "non_operating_gains" for f in analysis.flags):
        out.append(Development(
            "non_operating_gains",
            "Net income includes large non-operating gains.",
            "non-operating gains and investment income",
            ("gains on equity securities", "investment revaluation", "sale of investments", "one-off items"),
        ))


BRIDGE_NOTE = (
    "Arithmetic bridge on Yahoo statement lines showing WHERE net income changed (operating income, "
    "items below operating income, tax, non-controlling interests / discontinued / other below tax), "
    "not WHY. Check company filings before describing residual or below-tax items as one-off or non-operating."
)


def _profit_bridge(statements: CompanyStatements, currency: str | None) -> dict[str, object] | None:
    """Decompose period-over-period net income change into operating, below-operating, tax and below-tax parts."""
    annual, quarterly = statements.annual, statements.quarterly
    lines = (
        ("revenue", REVENUE),
        ("gross_profit", ("Gross Profit",)),
        ("operating_income", ("Operating Income",)),
        ("interest_expense", ("Interest Expense",)),
        ("other_income_expense", ("Other Income Expense",)),
        ("unusual_items", ("Total Unusual Items",)),
        ("pretax_income", ("Pretax Income",)),
        ("tax_provision", ("Tax Provision",)),
        ("net_income", NET_INCOME),
        ("selling_general_administration", ("Selling General And Administration",)),
        ("research_and_development", ("Research And Development",)),
        ("depreciation_and_amortization", ("Depreciation And Amortization",)),
        ("net_income_including_noncontrolling_interests", ("Net Income Including Noncontrolling Interests",)),
        ("discontinued_operations_income", ("Net Income Discontinuous Operations",)),
    )

    def ttm_pair(aliases: Sequence[str]):
        series = _pick(quarterly, aliases)
        return _ttm(series), _ttm_prior(series)

    def fy_pair(aliases: Sequence[str]):
        items = _recent(_pick(annual, aliases), 2)
        return (items[0] if items else None), (items[1] if len(items) > 1 else None)

    comparisons = []
    for label, getter, period_prefix in (
        ("TTM vs previous-year TTM", ttm_pair, "TTM ending"),
        ("fiscal year vs previous fiscal year", fy_pair, "fiscal year ending"),
    ):
        pairs = {name: getter(aliases) for name, aliases in lines}
        cur = {n: p[0][1] for n, p in pairs.items() if p[0]}
        old = {n: p[1][1] for n, p in pairs.items() if p[1]}
        now_end = pairs["net_income"][0][0] if pairs["net_income"][0] else None
        before_end = pairs["net_income"][1][0] if pairs["net_income"][1] else None
        if not now_end or not before_end or "operating_income" not in cur or "operating_income" not in old:
            continue

        ni_change = cur["net_income"] - old["net_income"]
        op_change = cur["operating_income"] - old["operating_income"]
        parts: dict[str, float] = {"operating_income": op_change}
        limitations: list[str] = []
        findings = [
            (
                f"Net income changed by {format_amount(ni_change, currency)} ({(cur['net_income'] / old['net_income'] - 1) * 100:.1f}%)"
                if old["net_income"] > 0
                else f"Net income changed by {format_amount(ni_change, currency)}"
            ) + f" from {period_prefix} {before_end} to {period_prefix} {now_end}."
        ]

        below_tax_keys: list[str] = []
        if {"pretax_income", "tax_provision"} <= cur.keys() & old.keys():
            parts["items_below_operating_income"] = (cur["pretax_income"] - cur["operating_income"]) - (old["pretax_income"] - old["operating_income"])
            parts["tax"] = -(cur["tax_provision"] - old["tax_provision"])
            residual = ni_change - sum(parts.values())
            incl = "net_income_including_noncontrolling_interests"
            disc = "discontinued_operations_income"
            if incl in cur and incl in old:
                nci_change = (cur[incl] - cur["net_income"]) - (old[incl] - old["net_income"])
                parts["non_controlling_interests"] = -nci_change
                residual -= parts["non_controlling_interests"]
                below_tax_keys.append("non_controlling_interests")
                findings.append(
                    f"Consolidated net income changed by {format_amount(cur[incl] - old[incl], currency)} "
                    f"vs attributable net income {format_amount(ni_change, currency)}."
                )
            if disc in cur and disc in old:
                parts["discontinued_operations"] = cur[disc] - old[disc]
                residual -= parts["discontinued_operations"]
                below_tax_keys.append("discontinued_operations")
            parts["other_below_tax"] = residual
            below_tax_keys.append("other_below_tax")
            if abs(residual) > 0 and (incl not in cur or disc not in cur):
                limitations.append(
                    "Yahoo does not itemise all lines between pretax-less-tax and net income (e.g. minority interests "
                    "or discontinued operations); verify in the company's report rather than calling it one-off."
                )
            if cur["pretax_income"] > 0 and old["pretax_income"] > 0:
                findings.append(
                    f"Effective tax rate: {old['tax_provision'] / old['pretax_income'] * 100:.1f}% -> "
                    f"{cur['tax_provision'] / cur['pretax_income'] * 100:.1f}%."
                )
        else:
            parts["everything_below_operating_income"] = ni_change - op_change
            limitations.append("Pretax income or tax is missing, so below-operating items and tax cannot be separated.")

        below_tax_total = sum(parts[k] for k in below_tax_keys)
        if not ni_change:
            origin = "no_change"
        elif below_tax_keys and below_tax_total / ni_change >= 0.5:
            origin = "mainly_below_tax"
        elif op_change / ni_change >= 0.7:
            origin = "mainly_operating_income"
        elif (ni_change - op_change) / ni_change >= 0.7:
            origin = "mainly_below_operating_income"
        else:
            origin = "mixed"

        if cur.get("revenue") and old.get("revenue"):
            m_now, m_old = cur["operating_income"] / cur["revenue"], old["operating_income"] / old["revenue"]
            findings.append(f"Operating margin: {m_old * 100:.1f}% -> {m_now * 100:.1f}% ({(m_now - m_old) * 100:+.1f} pp).")
        findings.append(f"Operating income changed by {format_amount(op_change, currency)}; origin: {origin.replace('_', ' ')}.")
        if "unusual_items" not in cur:
            limitations.append("Yahoo reports no unusual-items line, so exceptional items cannot be isolated.")

        item_lines = [
            {
                "item": n,
                "current": format_amount(cur[n], currency),
                "prior": format_amount(old[n], currency),
                "change": format_amount(cur[n] - old[n], currency),
                "change_percent": f"{(cur[n] / old[n] - 1) * 100:.1f}%" if old[n] > 0 else None,
            }
            for n, _ in lines
            if n in cur and n in old
        ]
        attribution = [
            {
                "item": name,
                "contribution_to_net_income_change": format_amount(value, currency),
                "share_of_net_income_change_percent": f"{value / ni_change * 100:.0f}%" if ni_change else None,
            }
            for name, value in parts.items()
        ]
        ratios = [
            {
                "item": f"{name}_to_revenue",
                "current": f"{cur[name] / cur['revenue'] * 100:.1f}%",
                "prior": f"{old[name] / old['revenue'] * 100:.1f}%",
            }
            for name in ("gross_profit", "selling_general_administration", "research_and_development", "depreciation_and_amortization")
            if cur.get(name) is not None and old.get(name) is not None and cur.get("revenue") and old.get("revenue")
        ]
        comparisons.append({
            "comparison": label,
            "current_period": f"{period_prefix} {now_end}",
            "prior_period": f"{period_prefix} {before_end}",
            "lines": item_lines,
            "net_income_change_attribution": attribution,
            "origin_of_net_income_change": origin,
            "cost_ratios_to_revenue": ratios,
            "findings": findings,
            "limitations": limitations,
        })
    if not comparisons:
        return None
    return {"currency": currency, "comparisons": comparisons, "note": BRIDGE_NOTE}


def period_alignment(analyses: Sequence[FinancialAnalysis]) -> dict[str, object]:
    """Check whether companies' trailing periods and currencies align for comparison."""
    periods = {
        a.provider_symbol: {
            "trailing_twelve_months_end": str(a.ttm_end) if a.ttm_end else None,
            "latest_fiscal_year_end": str(a.fiscal_year_end) if a.fiscal_year_end else None,
            "currency": a.currency,
        }
        for a in analyses
    }
    ends = [a.ttm_end for a in analyses if a.ttm_end]
    notes = []
    missing = [a.provider_symbol for a in analyses if not a.ttm_end]
    if missing:
        notes.append(f"No trailing-12-month figures for {', '.join(missing)}: their fiscal-year figures cover an older period than the others' TTM; do not compare directly.")
    if len(ends) > 1 and (max(ends) - min(ends)).days > COMPARABLE_DAYS:
        notes.append(f"Trailing periods end on different dates ({min(ends)} to {max(ends)}); the 12-month windows only partly overlap.")
    currencies = {a.currency for a in analyses if a.currency}
    if len(currencies) > 1:
        notes.append(f"Reporting currencies differ ({', '.join(sorted(currencies))}); compare ratios and growth rates, not absolute amounts.")
    return {"periods": periods, "comparable": not notes, "notes": notes}


def _period_kind(basis: str) -> str:
    lowered = basis.lower()
    for kind, words in (
        ("ttm", ("trailing 12 months",)),
        ("fiscal_year", ("fiscal year",)),
        ("quarter", ("quarter ending",)),
        ("balance_sheet", ("balance sheet", "equity at")),
        ("forward", ("forward",)),
    ):
        if any(word in lowered for word in words):
            return kind
    return "other"


def _row_comparability(values: Mapping[str, Figure | None]) -> tuple[bool, str]:
    missing = [symbol for symbol, figure in values.items() if figure is None]
    if missing:
        return False, f"Not available for {', '.join(missing)}; the companies cannot be compared on this metric."
    kinds = {_period_kind(f.basis) for f in values.values() if f is not None}
    if len(kinds) > 1:
        return False, f"Different period types are mixed ({', '.join(sorted(kinds))})."
    ends = [date.fromisoformat(m.group()) for f in values.values() if f and (m := _DATE.search(f.basis))]
    if "forward" not in kinds and len(ends) == len(values) and (max(ends) - min(ends)).days > COMPARABLE_DAYS:
        return False, f"Period ends differ by more than {COMPARABLE_DAYS} days ({min(ends)} to {max(ends)})."
    return True, "Same period type and aligned period ends."


def comparison_table(analyses: Sequence[FinancialAnalysis]) -> dict[str, object]:
    """Side-by-side currency-free ratios for a company and its peers."""
    metrics = (
        "revenue_growth_ttm_yoy", "revenue_growth_fy", "revenue_growth_latest_quarter_yoy",
        "net_income_growth_ttm_yoy", "operating_margin_ttm", "net_margin_ttm", "operating_margin_fy", "net_margin_fy",
        "roe_ttm", "roic_fy", "fcf_margin_ttm", "net_debt_to_ebitda_ttm", "ev_to_ebitda_ttm",
        "price_to_sales_ttm", "fcf_yield_ttm", "price_to_book", "trailing_pe", "forward_pe",
    )
    notes = []
    if len({a.profile for a in analyses}) > 1:
        notes.append("Financial and non-financial companies are mixed; metrics that do not apply to both are left blank.")
    rows = []
    for name in metrics:
        values = {a.provider_symbol: a.figure(name) for a in analyses}
        if not any(values.values()):
            continue
        comparable, note = _row_comparability(values)
        rows.append({
            "metric": name,
            "comparable_periods": comparable,
            "comparability_note": note,
            "values": {symbol: ({"display": f.display, "basis": f.basis} if f else None) for symbol, f in values.items()},
        })
    return {
        "rows": rows,
        "periods": {a.provider_symbol: {"fiscal_year_end": str(a.fiscal_year_end), "ttm_end": str(a.ttm_end)} for a in analyses},
        "period_alignment": period_alignment(analyses),
        "notes": notes + [
            "Prefer rows whose comparable_periods is true (same period type, ends within ~100 days). "
            "Disclose non-comparable or missing rows and draw no strong conclusion from them; "
            "fiscal-year (_fy) rows are fallbacks and not comparable with TTM.",
        ],
    }


def _history_table(
    annual, revenue_a, income_a, op_a, ocf_a, capex_a,
    ttm_end, revenue_ttm, income_ttm, op_ttm, fcf_ttm, capex_ttm, financial, currency,
) -> dict[str, object] | None:
    """Fiscal years side by side with TTM; missing cells stay empty."""
    years = sorted({d for series in (revenue_a, income_a) for d in series}, reverse=True)[:4]
    if not years:
        return None
    years.reverse()
    debt_a, cash_a = _pick(annual, ("Total Debt",)), _pick(annual, CASH)
    columns = [f"FY {d.isoformat()}" for d in years] + ([f"TTM {ttm_end.isoformat()}"] if ttm_end else [])

    amount = lambda v: format_amount(v, currency) if v is not None else None  # noqa: E731
    pct = lambda num, den: f"{num / den * 100:.1f}%" if num is not None and den else None  # noqa: E731
    rows: list[dict[str, object]] = []

    def row(metric: str, fy_cells: list[str | None], ttm_cell: str | None) -> None:
        cells = [*fy_cells, *([ttm_cell] if ttm_end else [])]
        if any(c is not None for c in cells):
            rows.append({"metric": metric, "values": dict(zip(columns, cells))})

    row("revenue", [amount(revenue_a.get(d)) for d in years], amount(revenue_ttm[1] if revenue_ttm else None))
    if not financial:
        row("operating_margin", [pct(op_a.get(d), revenue_a.get(d)) for d in years],
            pct(op_ttm[1] if op_ttm else None, revenue_ttm[1] if revenue_ttm else None))
    row("net_income", [amount(income_a.get(d)) for d in years], amount(income_ttm[1] if income_ttm else None))
    row("net_margin", [pct(income_a.get(d), revenue_a.get(d)) for d in years],
        pct(income_ttm[1] if income_ttm else None, revenue_ttm[1] if revenue_ttm else None))
    if not financial:
        fy_fcf = lambda d: (ocf_a[d] - abs(capex_a[d])) if d in ocf_a and d in capex_a else None  # noqa: E731
        row("free_cash_flow", [amount(fy_fcf(d)) for d in years], amount(fcf_ttm))
        row("capital_expenditure", [amount(abs(capex_a[d])) if d in capex_a else None for d in years],
            amount(abs(capex_ttm[1]) if capex_ttm else None))
        row("net_debt_negative_means_net_cash",
            [amount(debt_a[d] - cash_a[d]) if d in debt_a and d in cash_a else None for d in years], None)
    if not rows:
        return None
    return {
        "columns": columns,
        "rows": rows,
        "notes": [
            "Fiscal years come from Yahoo's annual statements; TTM is the last four quarters and overlaps with the latest FY.",
            "An empty value (null) means unavailable; nothing is estimated. Same reporting currency throughout.",
        ],
    }
