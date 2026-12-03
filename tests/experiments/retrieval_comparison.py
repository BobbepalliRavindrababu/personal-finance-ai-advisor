
import json
import statistics
import time
from pathlib import Path

from app.rag.vector_store import get_vector_store
from app.rag.reranker import rerank_documents
from app.rag.retriever import RRF_K, CANDIDATE_K


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data/evaluation/golden_dataset.json"
RESULTS_DIR = PROJECT_ROOT / "data/evaluation/results"

TOP_K = 3


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    return dataset["records"]


def calculate_evidence_coverage(reference_context, documents):
    """
    Estimate reference evidence coverage using normalized word overlap.

    This is a diagnostic metric, not a semantic relevance score.
    """
    reference_words = set(reference_context.lower().split())

    if not reference_words:
        return 0.0

    retrieved_text = " ".join(
        document.page_content for document in documents
    ).lower()

    retrieved_words = set(retrieved_text.split())

    return round(
        len(reference_words & retrieved_words) / len(reference_words),
        4
    )


def run_baseline(vector_store, question):
    """Original ChromaDB-only top-3 retrieval."""

    start = time.perf_counter()

    documents = vector_store.similarity_search(
        question,
        k=TOP_K
    )

    elapsed = time.perf_counter() - start

    return documents, elapsed, 0.0



def run_cross_encoder_pipeline(vector_store, question):
    """ChromaDB top-10 followed by cross-encoder top-3."""

    retrieval_start = time.perf_counter()

    documents = vector_store.similarity_search(
        question,
        k=max(CANDIDATE_K, TOP_K)
    )

    retrieval_time = time.perf_counter() - retrieval_start

    if not documents:
        return [], retrieval_time, 0.0

    rerank_start = time.perf_counter()

    cross_results = rerank_documents(
        question=question,
        documents=documents,
        top_k=TOP_K
    )

    final_documents = [
        document for document, score in cross_results
    ]

    rerank_time = time.perf_counter() - rerank_start

    return final_documents, retrieval_time, rerank_time


def run_current_pipeline(vector_store, question):
    """ChromaDB top-10 + cross-encoder + RRF top-3."""

    retrieval_start = time.perf_counter()

    documents = vector_store.similarity_search(
        question,
        k=max(CANDIDATE_K, TOP_K)
    )

    retrieval_time = time.perf_counter() - retrieval_start

    if not documents:
        return [], retrieval_time, 0.0

    rerank_start = time.perf_counter()

    cross_results = rerank_documents(
        question=question,
        documents=documents,
        top_k=len(documents)
    )

    chroma_rank = {
        id(document): rank
        for rank, document in enumerate(documents, start=1)
    }

    cross_rank = {
        id(document): rank
        for rank, (document, _) in enumerate(cross_results, start=1)
    }

    rrf_results = []

    for document in documents:
        document_id = id(document)

        score = (
            1 / (RRF_K + chroma_rank[document_id])
            + 1 / (RRF_K + cross_rank[document_id])
        )

        rrf_results.append((document, score))

    rrf_results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    final_documents = [
        document
        for document, _ in rrf_results[:TOP_K]
    ]

    rerank_time = time.perf_counter() - rerank_start

    return final_documents, retrieval_time, rerank_time


def summarize(results, config):
    latencies = [row[f"{config}_total_seconds"] for row in results]
    coverages = [row[f"{config}_evidence_coverage"] for row in results]

    return {
        "configuration": config,
        "question_count": len(results),
        "mean_latency_seconds": round(statistics.mean(latencies), 4),
        "median_latency_seconds": round(statistics.median(latencies), 4),
        "mean_evidence_coverage": round(statistics.mean(coverages), 4),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    records = load_dataset()

    print("Loading existing ChromaDB vector store...")
    vector_store = get_vector_store()

    print(f"Questions: {len(records)}")
    print(f"ChromaDB chunks: {vector_store._collection.count()}")

    # Warm up the embedding model and ChromaDB before measurement.
    vector_store.similarity_search(
        records[0]["question"],
        k=TOP_K
    )
    # Warm up the cross-encoder before measurement.
    warmup_question = records[0]["question"]

    warmup_documents = vector_store.similarity_search(
        warmup_question,
        k=max(CANDIDATE_K, TOP_K)
    )

    rerank_documents(
        question=warmup_question,
        documents=warmup_documents,
        top_k=len(warmup_documents)
    )

    print("ChromaDB and cross-encoder warm-up completed.")

    
    results = []

    for index, record in enumerate(records, start=1):
        question_id = record["id"]
        question = record["question"]
        reference_context = record["reference_context"]

        print(f"\n[{index}/{len(records)}] {question_id}")

        # A — Baseline: ChromaDB top-3.
        baseline_docs, baseline_time, _ = run_baseline(
            vector_store, question
        )

        # B — Cross-Encoder: ChromaDB top-10 + cross-encoder top-3.
        cross_docs, cross_retrieval_time, cross_rerank_time = (
            run_cross_encoder_pipeline(vector_store, question)
        )

        # C — RRF: ChromaDB top-10 + cross-encoder + RRF top-3.
        current_docs, current_retrieval_time, current_rerank_time = (
            run_current_pipeline(vector_store, question)
        )

        baseline_coverage = calculate_evidence_coverage(
            reference_context, baseline_docs
        )
        cross_coverage = calculate_evidence_coverage(
            reference_context, cross_docs
        )
        current_coverage = calculate_evidence_coverage(
            reference_context, current_docs
        )

        row = {
            "id": question_id,
            "question": question,

            # A — Baseline
            "baseline_total_seconds": round(baseline_time, 6),
            "baseline_evidence_coverage": baseline_coverage,
            "baseline_retrieved": [
                {
                    "source": doc.metadata.get("source_file"),
                    "page": doc.metadata.get("page"),
                    "content": doc.page_content,
                }
                for doc in baseline_docs
            ],

            # B — Cross-Encoder
            "cross_encoder_retrieval_seconds": round(
                cross_retrieval_time, 6
            ),
            "cross_encoder_rerank_seconds": round(
                cross_rerank_time, 6
            ),
            "cross_encoder_total_seconds": round(
                cross_retrieval_time + cross_rerank_time, 6
            ),
            "cross_encoder_evidence_coverage": cross_coverage,
            "cross_encoder_retrieved": [
                {
                    "source": doc.metadata.get("source_file"),
                    "page": doc.metadata.get("page"),
                    "content": doc.page_content,
                }
                for doc in cross_docs
            ],

            # C — RRF
            "current_retrieval_seconds": round(
                current_retrieval_time, 6
            ),
            "current_rerank_seconds": round(
                current_rerank_time, 6
            ),
            "current_total_seconds": round(
                current_retrieval_time + current_rerank_time, 6
            ),
            "current_evidence_coverage": current_coverage,
            "current_retrieved": [
                {
                    "source": doc.metadata.get("source_file"),
                    "page": doc.metadata.get("page"),
                    "content": doc.page_content,
                }
                for doc in current_docs
            ],
        }

        results.append(row)

        print(
            f"A Baseline: {baseline_coverage:.4f} | "
            f"B Cross-Encoder: {cross_coverage:.4f} | "
            f"C RRF: {current_coverage:.4f}"
        )

    output_path = RESULTS_DIR / "retrieval_comparison.json"

    summary = {
        "dataset_questions": len(records),
        "baseline": summarize(results, "baseline"),
        "cross_encoder": summarize(results, "cross_encoder"),
        "current": summarize(results, "current"),
        "results": results,
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n========== EXPERIMENT SUMMARY ==========")
    print(json.dumps({
        "baseline": summary["baseline"],
        "cross_encoder": summary["cross_encoder"],
        "current": summary["current"],
    }, indent=2))

    print(f"\nDetailed results saved to: {output_path}")

if __name__ == "__main__":
    main()