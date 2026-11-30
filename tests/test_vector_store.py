
from app.ingestion.document_loader import load_and_split_documents
from app.rag.vector_store import create_vector_store


def main():

    # Load document chunks
    chunks = load_and_split_documents()

    # Generate embeddings and store them
    vector_store = create_vector_store(chunks)

    print("\n========== VECTOR STORE TEST ==========")

    # Test semantic search
    question = "What should individuals consider before investing?"

    print(f"\nSearch question: {question}")

    results = vector_store.similarity_search(
        question,
        k=3
    )

    print("\nTop 3 relevant results:")

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Source:", result.metadata.get("source_file"))
        print("Page:", result.metadata.get("page"))
        print("Content:", result.page_content[:300])


if __name__ == "__main__":
    main()
