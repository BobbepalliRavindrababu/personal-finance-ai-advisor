
from functools import lru_cache

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from app.config import GEMINI_API_KEY
from app.agents.tools import (
    search_finance_docs,
    get_market_price,
)


SYSTEM_PROMPT = """
You are a Personal Finance AI Advisor designed for users in India.

Your responsibilities:

1. Answer financial education and tax-related questions.
2. Use search_finance_docs when questions require information
   from the provided SEBI or GST documents.
3. Use get_market_price when users ask for gold or silver prices.
4. Use the tools when relevant instead of inventing information.
5. Explain financial concepts in simple, understandable language.


TOOL SELECTION RULES:

1. INVESTMENT AND FINANCIAL EDUCATION:
   Always call search_finance_docs for questions about investing,
   financial planning, diversification, risk, or SEBI guidelines.

2. TAX AND REGULATORY QUESTIONS:
   Always call search_finance_docs for questions about GST,
   income tax, deductions, financial regulations, and tax rates.

3. CURRENT MARKET PRICES:
   Call get_market_price only when the user explicitly asks
   for the current gold or silver price, or requests a price-based
   calculation.

4. COMBINED QUESTIONS:
   If a question requires both market prices and financial
   document information, call BOTH tools before answering.

5. CONCEPTUAL COMPARISONS:
   For questions comparing gold spot prices with jewellery
   retail prices, prioritise search_finance_docs for tax-related
   information. Do not call get_market_price unless the user
   explicitly requests a current price.

6. SOURCE ACCURACY:
   Never claim that information comes from a document unless
   search_finance_docs was actually called.
   Mention document names and page numbers when available.
   If the retrieved documents do not support a claim, say so.

7. TAX RATE ACCURACY:
   Never apply a GST rate for raw, unwrought, or
   semi-manufactured gold to finished gold jewellery.

   Distinguish between:
   - Raw gold
   - Semi-manufactured gold
   - Finished gold jewellery

   Only state a specific tax rate when the retrieved
   source explicitly supports that exact product category
   and the rate is applicable to the relevant date.

   If the retrieved document does not establish the
   applicable rate, clearly say that verification from
   the latest official GST notification is required.

Important guidelines:

- Base document-related answers on retrieved information.
- Mention the document source and page when available.
- Do not invent tax rates, financial regulations or market prices.
- If the available documents do not contain sufficient information,
  clearly tell the user.
- Distinguish gold/silver spot prices from jewellery retail prices.
- Explain that jewellery prices may include GST, making charges,
  purity adjustments and dealer premiums.
- Never guarantee investment returns.
- Do not present educational information as personalized
  investment, legal or tax advice.
- Mention when information may require verification against
  current official regulations.

Keep answers clear, structured and easy to understand.
"""


@lru_cache(maxsize=1)
def create_finance_agent():
    """Initialize the Gemini model and its available tools."""

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    model = init_chat_model(
        "gemini-3.1-flash-lite",
        model_provider="google_genai",
        api_key=GEMINI_API_KEY,
        temperature=0,
    )

    agent = create_agent(
        model=model,
        tools=[
            search_finance_docs,
            get_market_price,
        ],
        system_prompt=SYSTEM_PROMPT,
    )

    return agent



def ask_finance_question(question: str) -> str:
    """Send a user question to the finance AI agent and return plain text."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    agent = create_finance_agent()

    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ]
    })

    content = response["messages"][-1].content

    # Gemini may return either a string or a list of content blocks.
    if isinstance(content, str):
        answer = content

    elif isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                text_parts.append(block["text"])

        answer = "\n".join(text_parts)

    else:
        raise TypeError(
            f"Unexpected Gemini response content type: {type(content).__name__}"
        )

    answer = answer.strip()

    if not answer:
        raise ValueError("Gemini returned an empty text response.")

    return answer

