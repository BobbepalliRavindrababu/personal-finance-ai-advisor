
from app.rag.retriever import retrieve_finance_context


def main():

    questions = [
        "What should individuals consider before investing?",
        "What is GST and how does it work?",
        "What are the risks associated with investing?",
        "How should someone plan their financial goals?"
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("=" * 70)

        results = retrieve_finance_context(question, k=3)

        for index, result in enumerate(results, start=1):

            print(f"\nResult {index}")
            print("Source:", result["source"])
            print("Page:", result["page"])
            print("Content:", result["content"][:400])


if __name__ == "__main__":
    main()
