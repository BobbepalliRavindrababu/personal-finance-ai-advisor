
from functools import lru_cache

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_reranker():
    """
    Load and cache the cross-encoder model.

    CPU is used to keep the implementation compatible
    with laptops without a dedicated GPU.
    """
    return CrossEncoder(
        MODEL_NAME,
        device="cpu"
    )


def rerank_documents(question: str, documents: list, top_k: int = 5):
    """
    Rerank retrieved documents according to their relevance
    to the user's question.

    Returns the highest-scoring documents with their scores.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if not documents:
        return []

    reranker = get_reranker()

    # Create question-document pairs for the cross-encoder.
    pairs = [
        (question, document.page_content)
        for document in documents
    ]

    # Calculate relevance scores.
    scores = reranker.predict(pairs)

    # Combine documents with their scores.
    scored_documents = list(zip(documents, scores))

    # Sort by relevance score (highest first).
    scored_documents.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Return only the best top_k documents.
    return [
        (document, float(score))
        for document, score in scored_documents[:top_k]
    ]
