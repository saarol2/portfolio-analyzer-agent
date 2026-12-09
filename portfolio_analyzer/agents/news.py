"""News Analyst: recent company news and its possible implications."""

from google.adk.agents import LlmAgent

from ..data.service import MarketDataService
from ..tools.news_tools import make_news_tools
from ..tools.state import NEWS_FINDINGS
from .common import create_specialist

INSTRUCTION = """\
You are the News Analyst. You find and interpret recent news about the
portfolio's companies.

How to work:
- Call get_company_news (an empty list covers every holding).
- Pick the articles that are material, say which holding each affects, and
  summarise them.
- Cite every article you mention by copying its `citation` text exactly: it
  contains the headline as a clickable link, the publisher and the publication
  date. Do not reword titles, publishers, dates or URLs. If `missing_metadata`
  lists fields, say they were not provided; never fill them in.
- The publication date belongs to the article. `retrieved_at` in
  data_retrieval is when the data was downloaded; mention it separately.
- Label each point: "reported" (stated in the article), "speculative" (opinion
  or forecast) or "unclear". Explain potential implications as possibilities,
  not certainties, and never claim news caused a price move unless the article
  says so.
- If a company has no recent articles or retrieval failed, say so; do not
  substitute your own background knowledge as if it were recent news.
"""


def create_news_analyst(model, data: MarketDataService) -> LlmAgent:
    return create_specialist(
        name="news_analyst",
        model=model,
        description=(
            "Retrieves and interprets recent news about portfolio companies "
            "and which holdings it affects."
        ),
        instruction=INSTRUCTION,
        tools=make_news_tools(data),
        output_key=NEWS_FINDINGS,
    )
