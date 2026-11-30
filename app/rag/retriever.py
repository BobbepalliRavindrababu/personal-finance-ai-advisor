
from app.rag.vector_store import get_vector_store


def retrieve_finance_context(question: str, k: int = 3):
    """
    Retrieve relevant financial document chunks
    for a user's question.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    # Connect to the existing ChromaDB vector store
    vector_store = get_vector_store()

    # Retrieve the top-k relevant document chunks
    results = vector_store.similarity_search(
        question,
        k=k
    )

    # Format retrieved information
    retrieved_context = []

    for document in results:

        retrieved_context.append({
            "content": document.page_content,
            "source": document.metadata.get("source_file", "Unknown"),
            "page": document.metadata.get("page"),
            "source_url": document.metadata.get("source_url")
        })

    return retrieved_context
