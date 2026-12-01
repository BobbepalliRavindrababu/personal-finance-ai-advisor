
import requests

from langchain_core.tools import tool
from app.rag.retriever import retrieve_finance_context


# Tool 1: Search financial documents
@tool
def search_finance_docs(question: str) -> str:
    """
    Search the SEBI financial education and GST documents
    for information relevant to the user's question.
    """

    results = retrieve_finance_context(question, k=3)

    if not results:
        return "No relevant information found in the financial documents."

    formatted_results = []

    for index, result in enumerate(results, start=1):

        formatted_results.append(
            f"""
            Result {index}
            Source: {result['source']}
            Page: {result['page']}
            Content: {result['content']}
            """
        )

    return "\n".join(formatted_results)


# Tool 2: Fetch gold and silver market prices
@tool
def get_market_price(asset: str) -> str:
    """
    Fetch the current gold or silver spot price in Indian Rupees.
    Supported assets: gold, silver.
    Prices are returned per gram and per troy ounce.
    """

    symbols = {
        "gold": "XAU",
        "silver": "XAG"
    }

    asset = asset.strip().lower()

    if asset not in symbols:
        return "Unsupported asset. Please specify gold or silver."

    symbol = symbols[asset]

    url = f"https://api.gold-api.com/price/{symbol}/INR"

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        data = response.json()

        price_per_ounce = data.get("price")

        if not isinstance(price_per_ounce, (int, float)) or price_per_ounce <= 0:
            return f"Could not retrieve a valid {asset} price."

        # One troy ounce = 31.1035 grams
        price_per_gram = price_per_ounce / 31.1035

        updated_at = data.get("updatedAt", "Not provided")

        return (
            f"{asset.title()} spot price:\n"
            f"Price per gram: ₹{price_per_gram:,.2f}\n"
            f"Price per troy ounce: ₹{price_per_ounce:,.2f}\n"
            f"Last updated (UTC): {updated_at}\n"
            f"Source: Gold API"
        )

    except requests.RequestException as error:
        return f"Market price service is currently unavailable: {error}"

    except (ValueError, TypeError) as error:
        return f"Could not process the market price response: {error}"
