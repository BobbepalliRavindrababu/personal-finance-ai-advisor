
from app.ingestion.document_loader import load_and_split_documents


def main():
    chunks = load_and_split_documents()

    print("\n========== DOCUMENT INGESTION TEST ==========")
    print("Total chunks:", len(chunks))

    if chunks:
        print("\nFirst chunk content:")
        print(chunks[0].page_content[:500])

        print("\nFirst chunk metadata:")
        print(chunks[0].metadata)


if __name__ == "__main__":
    main()
