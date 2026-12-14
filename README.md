# Portfolio Analyzer: multi-agent portfolio assistant (Google ADK)

Chat with a **Portfolio Manager** agent about your stock portfolio. It delegates to
three specialists (Financial, News, Risk) and combines their findings.

## Run

```
pip install -r requirements.txt          # Python env with google-adk 2.x
copy .env.example .env                   # then fill in LEHMUS_API_KEY / BASE_URL / MODEL / FAST_MODEL
python -m portfolio_analyzer portfolio.csv [--base-currency EUR] [--symbol-map map.json] [--trace] [--timing]
python -m unittest discover -s tests     # offline tests, no network or API key needed
```

### Creating a portfolio CSV

If you write the CSV by hand rather than exporting from a broker, create a UTF-8 comma-separated
file with these exact five columns (no missing or extra columns, one row per holding):

```csv
Symbol,Exchange,Quantity,AverageCostPerShare,Currency
GOOGL,NASDAQ,5,175.00,USD
ATCO-B,SFB,20,145.00,SEK
SAP,XETRA,3,250.00,EUR
ASML,AMS,2,700.00,EUR
ROP,SWX,2,280.00,CHF
```

Formatting and mapping rules:

- **Numbers:** use a dot (`.`) as decimal separator with no currency symbols or thousands separators;
  `Quantity` and `AverageCostPerShare` must be positive, and `(Symbol, Exchange)` pairs must be unique.
- **Currency:** use the stock's **trading/listing currency** (supported: `AUD`, `CAD`, `CHF`, `DKK`,
  `EUR`, `GBP`, `JPY`, `NOK`, `SEK`, `USD`). The analyzer converts values to `--base-currency` automatically.
- **Exchange:** accepts any ISO 10383 MIC code supported by Yahoo Finance (e.g. `XNAS`, `XNYS`, `XSTO`,
  `XCSE`, `XHEL`, `XOSL`, `XETR`, `XAMS`, `XSWX`, `XLON`, `XPAR`, `XBRU`, `BMEX`, `MTAA`, `XTSE`) or
  common aliases (`NASDAQ`, `NYSE`, `SFB`/`STO`, `CPH`/`CSE`, `HEL`/`HELSINKI`, `OSL`, `XETRA`/`ETR`,
  `FRA`, `AMS`, `SWX`/`SIX`, `LSE`, `PAR`/`EPA`, `BRU`, `MAD`, `MIL`, `TSX`).
- **Symbol suffix:** you do not need to include the Yahoo exchange suffix (e.g. `ASML,AMS` resolves to
  `ASML.AS`), though an already-suffixed symbol like `SAP.DE,XETRA` is preserved without duplicating `.DE`.
- **Yahoo ticker overrides (`--symbol-map`):** if Yahoo Finance uses a different ticker than your broker
  (for example, Roche *Genussscheine* is `ROG` on SIX but `ROP.SW` on Yahoo), pass a JSON file keyed by
  `SYMBOL|EXCHANGE`:

  ```json
  {
    "ROG|SWX": "ROP.SW"
  }
  ```

  ```
  python -m portfolio_analyzer portfolio.csv --symbol-map symbol_map.json
  ```

Answers are rendered with [Rich](https://github.com/Textualize/rich) (Markdown, tables, links, a
spinner) when run in a terminal; when output is piped or redirected they are printed as plain
Markdown text with no colour codes.

In the chat: `/analyze` (full analysis), `/new [csv]` (fresh conversation, optionally another
portfolio), `/trace` (show which agents and tools ran), `/help`, `/exit`. Anything else is a
question for the Portfolio Manager, e.g. "Why is Novo Nordisk risky?", "How does it compare
with its competitors?", "What if I halved my Amazon position?", or a general question such as
"What is free cash flow?" (answered directly, without calling any specialist).

## Architecture

```
portfolio_manager (LlmAgent, talks to the user)
 ├─ tools: get_portfolio_valuation, get_portfolio_overview, create_scenario, refresh_market_data
 ├─ AgentTool → financial_analyst : get_company_fundamentals, get_financial_analysis, compare_companies,
 │                                  research_financial_development, assess_bank_capital
 ├─ AgentTool → news_analyst      : get_company_news, search_company_news (non-holdings, on request),
 │                                  research_company_development (official-source check, any company)
 ├─ AgentTool → risk_analyst      : get_portfolio_risk, compare_scenario_risk
 └─ AgentTool → full_portfolio_analysis (SequentialAgent)
        ├─ ParallelAgent: financial_analyst | news_analyst | risk_analyst
        └─ findings_collector (deterministic: returns all three findings)
```

**Pattern: hierarchical delegation with LLM-driven routing, plus parallel fan-out for the
comprehensive report.**

- The manager calls specialists as tools (`AgentTool`), so it keeps control of the conversation,
  can consult one or several specialists, and synthesises their answers. Plain `sub_agents`
  transfer would hand the conversation over to one specialist and prevent that.
- General concept questions are answered by the manager itself; anything about the user's
  portfolio or a holding goes to the owning specialist, even if earlier answers touched it.
- `/analyze` uses a `ParallelAgent` because the three analyses are independent; a final collector
  step is needed because `AgentTool` returns only the last event of a nested run.
- Specialists never calculate: every number comes from a Python tool (`portfolio_analyzer/tools/`),
  which wraps the data providers and `analytics/`. The LLM interprets and explains.
- Failures are contained: tool exceptions become error results the agent reports, and a failed
  model call becomes a notice, so one specialist failing never aborts the others.

## Source attribution and dates

Tools return provenance as data, so agents quote it instead of inventing it:

- **News**: each article has `title`, `publisher`, `published_at`, `url` and a ready-made
  Markdown `citation`. Missing fields stay null and are listed in `missing_metadata`.
- **Financials**: each metric has a `basis` (e.g. "trailing 12 months ending 2025-09-30",
  "forward analyst estimate"). Company data has `source` and `retrieved_at`. Yahoo Finance supplies
  no report publication date, so it is reported as not provided.
- **Risk**: every volatility, drawdown and correlation carries `history_start`/`history_end` and
  its observation count; the report states data frequency and requested lookback. Scenario
  comparisons include notes explaining, for example, why volatility can fall while maximum
  drawdown deepens. All risk output is labelled historical, not a forecast.
- `retrieved_at` (download time) is always kept separate from publication dates and reporting
  periods. Each result also says whether it came from the cache or was fresh.

## Financial analysis

`get_financial_analysis` (`analytics/financials.py`, fed by `data/financial_statements.py`) computes
everything in Python from Yahoo's annual and quarterly statements; each figure carries a `basis`
(fiscal year / TTM = last four consecutive quarters / latest quarter / forward estimate), a `display`
string with an ISO currency code (never converted, never "$" for non-USD) and a note.

- **Growth**: revenue YoY, 3-year CAGR, latest-quarter YoY, net income growth.
- **Profitability**: operating and net margin, ROE, ROIC.
- **Cash flow**: operating cash flow, capex, FCF (OCF - capex, from the statements), FCF margin,
  capex/revenue, FCF conversion.
- **Financial health**: cash, debt, net debt, net debt/EBITDA, interest coverage, current ratio.
- **Valuation**: trailing/forward P/E, P/S, P/B, EV/EBITDA, FCF yield.
- **Banks/insurers** get ROE, approximate ROTCE, net interest income growth and price to tangible
  book; CET1 and net interest margin are listed as unavailable. Metrics are not forced when data is missing.
- **Data-quality flags** are raised, not hidden: headline vs statement mismatches (net income,
  revenue, FCF), annual vs quarterly revenue basis mismatch, unusually high margins, large
  non-operating gains, negative FCF despite profit, missing/gappy TTM, stale data, currency mismatch,
  provider warnings. Flagged or missing figures are never replaced by other numbers.
- `summary` detail is used for regular analysis; `detailed` adds all figures and multi-year history.

## Evidence-based research

`research_financial_development` (a tool of the Financial Analyst, `data/research.py`) explains
notable changes such as falling free cash flow. It uses keyless DuckDuckGo search (`ddgs`), fetches
pages (HTML or PDF via `pypdf`, size-capped, non-public hosts refused) and returns verbatim passages.
Source priority: (1) official annual/interim reports and filings, (2) official earnings releases, IR
material, release wires and transcripts, (3) financial news/analysis. Official means the company's
own domain (from Yahoo's `website`) or sec.gov. Passages are chosen for relevance to the topic and the
candidate causes; `cause_support` states, deterministically, whether each cause is mentioned in the
retrieved text. The agent labels causes **confirmed** (a source states it), **plausible**, or
**unverified**, and must say a cause cannot be verified when `status` is `no_evidence_found`.
**Concise vs in-depth is structural.** `/analyze` runs a separate Financial Analyst variant
(`create_financial_analyst(overview=True)`) whose only tool is `get_financial_analysis`, so it cannot
research; it lists flagged developments as "not investigated". Research is available only to the
in-depth analyst (questions asking "why", for detail, sources or competitors).

**Evidence reaches the answer in code, not only through the model.** Every research call is logged in
session state; after each turn the app appends an *Evidence check* computed from it: the strongest
label each candidate cause can carry, the citations (publisher, kind, date) of sources that actually
support a candidate cause (with an excerpt when the text did not link them), and an explicit "no
relevant source was found" when nothing supported anything. Sources that support nothing are never
listed. `max_supported_label` is strict: CONFIRMED needs an official source (tier 1-2) with a sentence
that names the cause, uses an explicit causal connector ("due to", "driven by", "as a result of"), is
not hedged or forward-looking (uncertainty, may, expected, outlook) and sits in a passage about the
topic; otherwise the cause is PLAUSIBLE (mentioned) or UNCONFIRMED (not found). News can never
confirm. Pages that do not mention the company are discarded. Developments (net income decline,
net margin far below operating margin, capex vs operating cash flow, low/high P/E, non-operating
gains, FCF deterioration) tell the agent what to investigate and for which period. Detailed analysis
also returns a multi-year `history_table` (fiscal years plus TTM; gaps stay empty), a
`period_alignment` check for multi-company comparisons, and, when non-operating income is large,
its breakdown and an approximate P/E excluding it with the method spelled out.
Every link the agent writes is checked against the URLs tools actually retrieved; the CLI warns
about any that were not (`TurnResult.unverified_links`).

## Competitor validation

The Financial Analyst proposes up to three peers per holding as `{ticker, name, relationship,
rationale}`. `compare_companies` rejects invalid, duplicate or unjustified suggestions, tickers whose
Yahoo company name does not match the stated name (wrong ticker) and peers Yahoo has no data for
(with a coded, specific reason). Peers need not be portfolio holdings. A peer in a different Yahoo
sector is kept with a caveat. A peer is only a `direct_competitor_candidate` if it was claimed
direct **and** shares Yahoo's industry; otherwise it is a `broader_industry_peer`. Kept peers are
compared in one table of ratios (growth, margins, ROE/ROIC, FCF margin, leverage, valuation) with
periods and data-quality flags. These are model suggestions screened by Yahoo's classification,
not verified facts, and a lower P/E is not called "undervalued" on its own.

## Session state and data

- One ADK session per conversation (`InMemorySessionService`). Session state (JSON only, see
  `tools/state.py`) holds the original `portfolio`, `provider_symbols`, `base_currency`,
  `conversation_id`, hypothetical `scenarios`, and each specialist's latest findings
  (`output_key`). ADK copies state into a specialist's nested run and merges changes back.
- Conversation history stays in the session, so follow-ups keep context.
- Large provider data (prices, fundamentals, news) is cached in `MarketDataService`
  (`data/service.py`), keyed by `conversation_id`, with a 30-minute TTL. `refresh_market_data`
  forces fresh data.
- Scenarios (`create_scenario`) are stored separately; the original portfolio is never modified.
- `/new` creates a new session and conversation id and drops the old cache.
- Only portfolio holdings can be analysed; other companies appear only as peers in comparisons.

## Layout

```
portfolio_analyzer/
  agents/      manager.py financial.py news.py risk.py pipeline.py common.py
  tools/       manager_tools.py financial_tools.py news_tools.py risk_tools.py state.py
  data/        portfolio.py symbols.py market_data.py fundamentals.py financial_statements.py
               research.py news.py snapshot.py service.py
  analytics/   metrics.py (valuation, risk, scenarios' maths)  financials.py (statement metrics, flags)
  app.py       runner, session, tool-call trace      cli.py  terminal loop (no agent logic)
  llm.py       Lehmus model from .env                __main__.py  `python -m portfolio_analyzer`
tests/         offline tests (scripted LLM + fake providers drive the real ADK agent tree)
```

Dependencies point one way: `data` ← `analytics` ← `tools` ← `agents` ← `app` ← `cli`.

## Limitations

- Routing and peer choices depend on the LLM following its instructions; use `/trace` to see
  what actually ran. Peer tickers come from the model's knowledge and are sometimes wrong
  (the tool rejects and reports unavailable ones).
- Yahoo's sector/industry labels can miss genuine cross-sector competitors; such peers are kept
  with a caveat rather than rejected.
- Financial data is Yahoo's: statements can be missing, restated, or inconsistent with headline
  figures (flagged, not corrected). Yahoo has no previous-year TTM when it returns fewer than eight
  quarters (growth then falls back to fiscal year vs prior fiscal year, never FY vs TTM), and no CET1 or
  net interest margin: CET1 is researched from the bank's own disclosures and compared with its
  requirement by `assess_bank_capital` (which checks each figure against the retrieved passages and does
  not add the conservation buffer to the stress capital buffer under the US Standardized approach).
- The profit bridge splits non-controlling interests and discontinued operations only when Yahoo
  reports those lines; otherwise that amount is labelled unidentified and the annual report must be read.
- News ranking is a keyword heuristic (materiality score, impact channels, implication hint), not a judgement.
- Research depends on free web search, which is intermittent and slow (20-60 s per query; a research call
  takes 1-3 minutes). Documents are opened and read in full (PDFs up to 450 pages / 120 s, keeping page numbers);
  report links on official investor-relations index pages are followed. Script-rendered pages (e.g. abc.xyz) have
  no readable text: their links are followed, the page itself is reported as unreadable. SEC EDGAR (`www.sec.gov`)
  refuses clients that do not identify themselves: set `SEC_USER_AGENT` in `.env` ("Your Name your@email") or
  SEC filings are listed as not inspected. Passage selection is keyword-based; whether a passage really explains a
  figure is for the model to judge, labelled CONFIRMED / INTERPRETATION / UNVERIFIED HYPOTHESIS.
- Risk uses one year of daily history and today's weights; it describes the past only.
- Scenarios can change quantities, remove existing holdings or apply an assumed instantaneous price
  move to them (follow-ups build on an earlier scenario with `base_scenario_id`); they cannot add new
  securities. A price move changes values and weights only; the recalculated risk applies the new weights
  to the same history and is not a forecast.
- Risk contributions use the covariance of one year of daily returns (Euler allocation of variance).
- Yahoo price/profile/news lookups are retried (3 price attempts, 1 retry for others); failures are
  never cached or replaced by other data.
- The News Analyst has no separate article-details tool: Yahoo's feed already returns each
  article's summary and link.
