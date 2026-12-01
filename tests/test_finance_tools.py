
from app.agents.tools import search_finance_docs, get_market_price


def main():

    # Test 1: Financial document search
    print("\n========== DOCUMENT SEARCH TOOL ==========")

    question = "What should individuals consider before investing?"

    result = search_finance_docs.invoke({
        "question": question
    })

    print(result)

    # Test 2: Gold market price
    print("\n========== GOLD PRICE TOOL ==========")

    gold_result = get_market_price.invoke({
        "asset": "gold"
    })

    print(gold_result)

    # Test 3: Silver market price
    print("\n========== SILVER PRICE TOOL ==========")

    silver_result = get_market_price.invoke({
        "asset": "silver"
    })

    print(silver_result)

    # Test 4: Invalid asset
    print("\n========== INVALID ASSET TEST ==========")

    invalid_result = get_market_price.invoke({
        "asset": "bitcoin"
    })

    print(invalid_result)


if __name__ == "__main__":
    main()
