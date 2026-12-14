# Portfolio Analyzer

Multi-agent stock portfolio assistant built with **Google ADK**. You chat with a **Portfolio Manager** agent that delegates to three specialists (**Financial**, **News**, **Risk**) and combines their findings. All numbers are calculated deterministically in Python; the LLM only interprets them.

**Intended use:** This tool is designed to help you monitor your existing portfolio, understand company fundamentals, news, and risk exposures, and explore what-if scenarios. It does **not** provide personalized financial advice, stock recommendations, or buy/sell/hold decisions.

## Quick start

```bash
pip install -r requirements.txt
copy .env.example .env                     # Linux/macOS: cp .env.example .env
copy portfolio.example.csv portfolio.csv   # Linux/macOS: cp portfolio.example.csv portfolio.csv
```

Fill in `.env`:
- `LEHMUS_API_KEY`, `LEHMUS_BASE_URL`
- `LEHMUS_MODEL` (Portfolio Manager & in-depth Financial Analyst)
- `LEHMUS_FAST_MODEL` (News Analyst, Risk Analyst & `/analyze` overview specialists)
- `SEC_USER_AGENT` (optional, e.g. `Your Name you@example.com` — required by `sec.gov` to read SEC filings)

Run the CLI (passing the path to your portfolio CSV) or the offline test suite:

```bash
python -m portfolio_analyzer portfolio.csv [--base-currency EUR] [--symbol-map map.json] [--trace] [--timing]
python -m unittest discover -s tests   # offline tests, no network or API key needed
```

*(Output renders with Rich in a terminal and as plain Markdown when piped.)*

## Portfolio CSV

Copy `portfolio.example.csv` to `portfolio.csv` (which is git-ignored) and replace the rows with your own holdings — or pass any CSV path to the command. The file must be UTF-8 with these five exact columns and one unique `(Symbol, Exchange)` row per holding:

```csv
Symbol,Exchange,Quantity,AverageCostPerShare,Currency
GOOGL,NASDAQ,5,175.00,USD
ATCO-B,SFB,20,145.00,SEK
ASML,AMS,2,700.00,EUR
ROP,SWX,2,280.00,CHF
```

- **Numbers:** `.` decimal separator, positive `Quantity` and `AverageCostPerShare`, no currency symbols.
- **Currency:** trading currency (`AUD`, `CAD`, `CHF`, `DKK`, `EUR`, `GBP`, `JPY`, `NOK`, `SEK`, `USD`); converted automatically to `--base-currency`.
- **Exchange:** ISO MIC codes (`XNAS`, `XNYS`, `XSTO`, `XCSE`, `XHEL`, `XETR`, `XAMS`, `XSWX`, `XLON`, `XPAR`, …) or common aliases (`NASDAQ`, `NYSE`, `SFB`, `CPH`, `HEL`, `XETRA`, `AMS`, `SWX`, `LSE`, `PAR`). Yahoo suffixes are added automatically.
- **Ticker overrides (`--symbol-map`):** pass a JSON file keyed by `SYMBOL|EXCHANGE` when Yahoo's ticker differs from your broker (e.g. `{"ROG|SWX": "ROP.SW"}`).

## Commands

| Command | Action |
|---|---|
| `/analyze` | Concise whole-portfolio report (Financial, News, and Risk specialists in parallel) |
| `/new [csv]` | Start a fresh session, optionally loading another portfolio CSV |
| `/trace` | Toggle display of agent and tool calls per turn |
| `/timing` | Toggle per-phase, model, tool, and data-fetch timing breakdown |
| `/help` / `/exit` | Show help / quit |

Anything else goes to the Portfolio Manager, e.g. *"Do a deep financial analysis of Alphabet"*, *"How does Novo Nordisk compare with Eli Lilly?"*, *"What if I halved my Amazon position?"*, *"Verify recent news on Roche's acquisition from official sources"*, or general finance questions (answered directly without calling specialists).

## Architecture

```text
portfolio_manager (LlmAgent)
 ├─ tools: get_portfolio_valuation, get_portfolio_overview, create_scenario, refresh_market_data
 ├─ AgentTool → financial_analyst : get_financial_analysis, compare_companies, research_financial_development
 ├─ AgentTool → news_analyst      : get_company_news, search_company_news, research_company_development
 ├─ AgentTool → risk_analyst      : get_portfolio_risk, compare_scenario_risk
 └─ AgentTool → full_portfolio_analysis (SequentialAgent)
        ├─ ParallelAgent: financial_analyst (overview) | news_analyst (overview) | risk_analyst (overview)
        └─ findings_collector (combines all three findings)
```

- **Deterministic analytics:** Statement metrics (growth, margins, ROE/ROIC, FCF, leverage, valuation, bank-specific metrics, non-operating earnings adjustments) live in `analytics/financials.py`; multi-currency valuation, volatility, drawdown, correlations, HHI, Euler risk contributions, and what-if scenarios live in `analytics/metrics.py`.
- **Evidence-based web research:** Both Financial and News specialists share `tools/research_tools.py` + `data/research.py` (`ddgs` web search, HTML/PDF fetching via `pypdf`, per-conversation caching, and time/topic budgets). Official filings and earnings releases outrank news, and claims are graded `CONFIRMED`, `INTERPRETATION`, or `UNVERIFIED HYPOTHESIS`.
- **Built-in guardrails:** After each turn, the app appends a code-generated **Data freshness** note (when Yahoo statements lag or lack 4 consecutive quarters for TTM), an **Evidence check** (summarizing verified sources and maximum supported claim labels), and warns on any unverified URLs.

## Layout

```text
portfolio_analyzer/
  agents/      manager.py financial.py news.py risk.py pipeline.py common.py
  tools/       manager_tools.py financial_tools.py news_tools.py risk_tools.py research_tools.py state.py
  data/        portfolio.py symbols.py market_data.py fundamentals.py financial_statements.py
               research.py news.py snapshot.py service.py
  analytics/   metrics.py financials.py
  app.py       ADK runner, session, trace & freshness guardrails
  cli.py       terminal chat loop (Rich / plain Markdown)
  llm.py       Lehmus model setup from .env
  timing.py    optional per-turn timing instrumentation
tests/         offline unittest suite (scripted LLM + fake providers)
```

Dependencies point one way: `data` ← `analytics` ← `tools` ← `agents` ← `app` ← `cli`.

## Limitations

- **Yahoo Finance data:** Statements can lag reported quarters, miss quarters needed for TTM, or omit bank metrics like CET1/NIM (flagged automatically rather than silently filled).
- **Web research:** Relies on keyless web search (`ddgs`) and public pages; `sec.gov` requires `SEC_USER_AGENT` in `.env`, and PDF reading is bounded (300 pages / 18 s per file, 50 s per research task).
- **Historical risk:** Risk metrics and Euler contributions use 1 year of daily returns with today's weights in the base currency; they describe the past and are not a forecast.
- **Scenarios:** Can adjust quantities, remove holdings, or apply instantaneous price moves to existing holdings only (cannot add new securities).
- **LLM judgment:** Routing, peer selection, and narrative synthesis depend on the LLM; use `/trace` to verify what ran.
