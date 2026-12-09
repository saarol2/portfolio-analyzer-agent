# Portfolio Analyzer: multi-agent portfolio assistant (Google ADK)

Chat with a **Portfolio Manager** agent about your stock portfolio. It delegates to
three specialists (Financial, News, Risk) and combines their findings.

## Run

```
pip install -r requirements.txt          # Python env with google-adk 2.x
copy .env.example .env                   # then fill in LEHMUS_API_KEY / BASE_URL / MODEL
python -m portfolio_analyzer portfolio.csv [--base-currency EUR] [--trace]
python -m unittest discover -s tests     # offline tests, no network or API key needed
```

Portfolio CSV (one row per holding):

```
Symbol,Exchange,Quantity,AverageCostPerShare,Currency
GOOGL,NASDAQ,5,175.00,USD
ATCO-A,SFB,20,145.00,SEK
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
 ├─ tools: get_portfolio_overview, create_scenario, refresh_market_data
 ├─ AgentTool → financial_analyst : get_company_fundamentals, compare_companies
 ├─ AgentTool → news_analyst      : get_company_news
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

## Competitor validation

The Financial Analyst proposes up to three peers per holding as `{ticker, relationship,
rationale}`. `compare_companies` rejects invalid, duplicate or unjustified suggestions, peers
Yahoo has no data for, and peers in a different Yahoo sector. A peer is only a
`direct_competitor_candidate` if it was claimed direct **and** shares Yahoo's industry; otherwise
it is a `broader_industry_peer`. These are model suggestions screened by Yahoo's classification,
not verified facts, and the agent is instructed to say so.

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
  data/        portfolio.py symbols.py market_data.py fundamentals.py news.py snapshot.py service.py
  analytics/   metrics.py (valuation, risk, scenarios' maths)  competitors.py (peer comparability)
  app.py       runner, session, tool-call trace      cli.py  terminal loop (no agent logic)
  llm.py       Lehmus model from .env                __main__.py  `python -m portfolio_analyzer`
tests/         offline tests (scripted LLM + fake providers drive the real ADK agent tree)
```

Dependencies point one way: `data` ← `analytics` ← `tools` ← `agents` ← `app` ← `cli`.

## Limitations

- Routing and peer choices depend on the LLM following its instructions; use `/trace` to see
  what actually ran. Peer tickers come from the model's knowledge and are sometimes wrong
  (the tool rejects and reports unavailable ones).
- Yahoo's sector/industry labels can miss genuine cross-sector competitors, so those are
  rejected conservatively.
- Risk uses one year of daily history and today's weights; it describes the past only.
- Scenarios can change or remove existing holdings, not add new securities.
- The News Analyst has no separate article-details tool: Yahoo's feed already returns each
  article's summary and link.
