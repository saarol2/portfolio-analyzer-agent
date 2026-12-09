# Portfolio Analyzer: multi-agent portfolio assistant (Google ADK)

Chat with a **Portfolio Manager** agent about your stock portfolio. It delegates to
three specialists (Financial, News, Risk) and combines their findings.

## Run

```
pip install -r requirements.txt          # Python env with google-adk 2.x
copy .env.example .env                   # then fill in LEHMUS_API_KEY / BASE_URL / MODEL
python -m portfolio_analyzer [portfolio.csv] [--base-currency EUR] [--trace]
python -m unittest discover -s tests     # offline tests, no network or API key needed
```

CSV columns: `Symbol,Exchange,Quantity,AverageCostPerShare,Currency` (see `mock_positions.csv`).

In the chat: `/analyze` (full analysis), `/new [csv]` (fresh conversation, optionally another
portfolio), `/trace` (show which agents and tools ran), `/help`, `/exit`. Anything else is a
question for the Portfolio Manager, e.g. "Why is Novo Nordisk risky?", "How does it compare
with Eli Lilly?", "What if I halved my Amazon position?".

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
- Focused questions go to the relevant specialist only. `/analyze` uses a `ParallelAgent`
  because the three analyses are independent; a final collector step is needed because
  `AgentTool` returns only the last event of a nested run.
- Specialists never calculate: every number comes from a Python tool (`portfolio_analyzer/tools/`),
  which wraps the data providers and `analytics.py`. The LLM interprets and explains.
- Failures are contained: tool exceptions become error results the agent reports, and a failed
  model call becomes a notice, so one specialist failing never aborts the others.

## Session state and data

- One ADK session per conversation (`InMemorySessionService`). Session state (JSON only, see
  `tools/state.py`) holds the original `portfolio`, `provider_symbols`, `base_currency`,
  `conversation_id`, hypothetical `scenarios`, and each specialist's latest findings
  (`output_key`). ADK copies state into a specialist's nested run and merges changes back.
- Conversation history stays in the session, so follow-ups keep context.
- Large provider data (prices, fundamentals, news) is cached in `MarketDataService`
  (`data_service.py`), keyed by `conversation_id`, with a 30-minute TTL. Every tool result says
  `retrieval: cache|fresh` with `fetched_at`; `refresh_market_data` forces fresh data.
- Scenarios (`create_scenario`) are stored separately; the original portfolio is never modified.
- `/new` creates a new session and conversation id and drops the old cache.

## Layout

```
portfolio_analyzer/
  agents/   manager.py financial.py news.py risk.py pipeline.py common.py
  tools/    manager_tools.py financial_tools.py news_tools.py risk_tools.py state.py
  app.py    runner, session, tool-call trace      cli.py  terminal loop (no agent logic)
  data_service.py  cache over providers           symbols.py  CSV ticker -> Yahoo ticker
  portfolio.py market_data.py fundamentals.py news.py analytics.py snapshot.py competitors.py
tests/      offline tests (scripted LLM + fake providers drive the real ADK agent tree)
```

Notes: the News Analyst has no separate "article details" tool; Yahoo's feed already returns
each article's summary and link in `get_company_news`. Scenarios support changing or removing
existing holdings, not adding new securities.
