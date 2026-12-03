
from app.rag.vector_store import get_vector_store
from app.rag.reranker import rerank_documents


CANDIDATE_K = 10
RRF_K = 60


def retrieve_finance_context(question: str, k: int = 5):
    """
    Retrieve candidate chunks from ChromaDB,
    combine Chroma and cross-encoder rankings using
    Reciprocal Rank Fusion (RRF), and return the top chunks.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    vector_store = get_vector_store()

    # Stage 1: Retrieve candidates using ChromaDB.
    candidate_count = max(CANDIDATE_K, k)

    documents = vector_store.similarity_search(
        question,
        k=candidate_count
    )

    if not documents:
        return []

    # Stage 2: Rank all candidates using the cross-encoder.
    cross_results = rerank_documents(
        question=question,
        documents=documents,
        top_k=len(documents)
    )

    # Stage 3: Record each document's position in both rankings.
    chroma_rank = {
        id(document): rank
        for rank, document in enumerate(documents, start=1)
    }

    cross_rank = {
        id(document): rank
        for rank, (document, _) in enumerate(cross_results, start=1)
    }

    # Stage 4: Combine rankings using Reciprocal Rank Fusion.
    rrf_results = []

    for document in documents:
        document_id = id(document)

        score = (
            1 / (RRF_K + chroma_rank[document_id])
            + 1 / (RRF_K + cross_rank[document_id])
        )

        rrf_results.append((document, score))

    # Python's stable sort preserves Chroma order when scores tie.
    rrf_results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    # Stage 5: Return the top-k combined results.
    retrieved_context = []

    for document, score in rrf_results[:k]:
        retrieved_context.append({
            "content": document.page_content,
            "source": document.metadata.get("source_file", "Unknown"),
            "page": document.metadata.get("page"),
            "source_url": document.metadata.get("source_url"),
            "rerank_score": score
        })

    return retrieved_context
