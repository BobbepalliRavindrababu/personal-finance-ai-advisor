
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import instructor
from litellm import acompletion

from langchain.chat_models import init_chat_model
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings as RagasHuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

from app.config import GEMINI_API_KEY
from app.rag.retriever import retrieve_finance_context


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"
OUTPUT_PATH = RESULTS_DIR / "ragas_results_rrf.json"

TOP_K = 5
MAX_RETRIES = 5
RETRY_DELAY_SECONDS = 5

METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    records = dataset["records"]

    required_fields = {
        "id",
        "question",
        "ground_truth",
        "reference_context",
        "source",
        "page",
    }

    for record in records:
        missing = required_fields - record.keys()

        if missing:
            raise ValueError(
                f"{record.get('id', 'Unknown')} missing fields: {missing}"
            )

    return records


def load_existing_results():
    """Load previous results so successful evaluations can be reused."""

    if not OUTPUT_PATH.exists():
        return {}

    try:
        with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
            saved_data = json.load(file)

        existing = {}

        for result in saved_data.get("results", []):
            if result.get("id") and "metrics" in result:
                existing[result["id"]] = result

        print(f"Loaded {len(existing)} previously evaluated records.")

        return existing

    except (json.JSONDecodeError, OSError) as error:
        print(f"Could not load previous results: {error}")
        return {}


def save_results(records, results_by_id):
    """Save progress atomically to avoid losing completed evaluations."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ordered_results = [
        results_by_id[record["id"]]
        for record in records
        if record["id"] in results_by_id
    ]

    averages = {}

    for metric_name in METRIC_NAMES:
        valid_scores = []

        for item in ordered_results:
            metric_data = item.get("metrics", {}).get(metric_name, {})
            score = metric_data.get("score")

            if isinstance(score, (int, float)):
                valid_scores.append(score)

        averages[metric_name] = (
            sum(valid_scores) / len(valid_scores)
            if valid_scores
            else None
        )

    output = {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(records),
        "evaluated_records": len(ordered_results),
        "top_k": TOP_K,
        "averages": averages,
        "results": ordered_results,
    }

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    temporary_path.replace(OUTPUT_PATH)


def create_evaluation_components():
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing.")

    client = instructor.from_litellm(
        acompletion,
        async_client=True,
    )

    ragas_llm = llm_factory(
        model="gemini/gemini-3.1-flash-lite",
        provider="google",
        client=client,
        adapter="litellm",
        api_key=GEMINI_API_KEY,
        temperature=0,
    )

    embeddings = RagasHuggingFaceEmbeddings(
        model="sentence-transformers/all-mpnet-base-v2",
        device="cpu",
        normalize_embeddings=True,
    )

    metrics = {
        "faithfulness": Faithfulness(llm=ragas_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=ragas_llm,
            embeddings=embeddings,
        ),
        "context_precision": ContextPrecision(llm=ragas_llm),
        "context_recall": ContextRecall(llm=ragas_llm),
    }

    return metrics


def generate_answer(question, contexts, chat_model):
    context_text = "\n\n".join(contexts)

    prompt = f"""
You are a Personal Finance AI Advisor for users in India.

Answer the question using only the supplied reference context.
Do not invent facts, rates, or regulations.
If the context does not contain enough information, say so.
Give a clear and concise answer.

Reference context:
{context_text}

Question:
{question}
"""

    response = chat_model.invoke(prompt)

    if isinstance(response.content, str):
        answer = response.content.strip()

    elif isinstance(response.content, list):
        parts = [
            block["text"]
            for block in response.content
            if isinstance(block, dict)
            and isinstance(block.get("text"), str)
        ]
        answer = "\n".join(parts).strip()

    else:
        raise TypeError("Unexpected Gemini response format.")

    if not answer:
        raise ValueError("Gemini returned an empty answer.")

    return answer


def is_retryable_error(error):
    """Identify temporary API, network, and service-capacity failures."""

    message = str(error).lower()

    retryable_terms = [
        "503",
        "502",
        "500",
        "504",
        "429",
        "service unavailable",
        "high demand",
        "resource exhausted",
        "rate limit",
        "timeout",
        "timed out",
        "connection error",
        "connection reset",
        "temporarily unavailable",
        "internal server error",
    ]

    return any(term in message for term in retryable_terms)


async def retry_async(operation, operation_name):
    """Retry an asynchronous operation after temporary failures."""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return await operation()

        except Exception as error:
            if not is_retryable_error(error) or attempt == MAX_RETRIES:
                raise

            delay = RETRY_DELAY_SECONDS * attempt

            print(
                f"{operation_name} failed "
                f"(attempt {attempt}/{MAX_RETRIES}): {error}"
            )
            print(f"Retrying in {delay} seconds...")

            await asyncio.sleep(delay)


async def retry_answer_generation(question, contexts, chat_model):
    """Retry Gemini answer generation when a temporary failure occurs."""

    async def operation():
        return await asyncio.to_thread(
            generate_answer,
            question,
            contexts,
            chat_model,
        )

    return await retry_async(operation, "Answer generation")


async def evaluate_metric(
    metric_name,
    metric,
    question,
    answer,
    contexts,
    ground_truth,
):
    """Execute one RAGAS metric with retry handling."""

    async def operation():
        if metric_name == "faithfulness":
            return await metric.ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            )

        if metric_name == "answer_relevancy":
            return await metric.ascore(
                user_input=question,
                response=answer,
            )

        if metric_name == "context_precision":
            return await metric.ascore(
                user_input=question,
                reference=ground_truth,
                retrieved_contexts=contexts,
            )

        return await metric.ascore(
            user_input=question,
            retrieved_contexts=contexts,
            reference=ground_truth,
        )

    return await retry_async(operation, metric_name)


async def evaluate_record(
    record,
    existing_result,
    chat_model,
    metrics,
    results_by_id,
    records,
):
    question = record["question"]

    # Retrieve fresh documents using the RRF pipeline.
    retrieved_documents = retrieve_finance_context(
        question,
        k=TOP_K,
    )

    contexts = [
        document["content"]
        for document in retrieved_documents
    ]

    if not contexts:
        raise ValueError("Retriever returned no context.")

    # Generate a fresh answer using the newly retrieved RRF contexts.
    answer = await retry_answer_generation(
        question,
        contexts,
        chat_model,
    )

    result = {
        "id": record["id"],
        "question": question,
        "source": record["source"],
        "page": record["page"],
        "ground_truth": record["ground_truth"],
        "reference_context": record["reference_context"],
        "generated_answer": answer,
        "retrieved_contexts": contexts,
        "retrieved_documents": retrieved_documents,
        "retrieved_count": len(contexts),
        "retrieval_method": "chroma_top10_cross_encoder_rrf_top5",
        "metrics": {},
    }

    # Save the answer and contexts before starting metric evaluation.
    results_by_id[record["id"]] = result
    save_results(records, results_by_id)

    for metric_name, metric in metrics.items():

        previous_score = result["metrics"].get(metric_name, {}).get("score")

        # A score of 0.0 is valid. Only None or a missing score is retried.
        if previous_score is not None:
            print(f"{metric_name}: already evaluated ({previous_score})")
            continue

        try:
            metric_result = await evaluate_metric(
                metric_name,
                metric,
                question,
                answer,
                contexts,
                record["ground_truth"],
            )

            result["metrics"][metric_name] = {
                "score": metric_result.value,
                "reason": metric_result.reason,
            }

            print(f"{metric_name}: {metric_result.value}")

        except Exception as error:
            result["metrics"][metric_name] = {
                "score": None,
                "error": str(error),
            }

            print(f"{metric_name}: ERROR - {error}")

        # Save immediately after every metric.
        results_by_id[record["id"]] = result
        save_results(records, results_by_id)

    return result


async def run_evaluation(limit=15):
    records = load_dataset()[:limit]

    results_by_id = load_existing_results()

    # Reuse results only when their question still matches the dataset.
    for record in records:
        previous = results_by_id.get(record["id"])

        if previous and previous.get("question") != record["question"]:
            print(f"Question changed for {record['id']}. Resetting its result.")
            results_by_id.pop(record["id"])

    metrics = create_evaluation_components()

    chat_model = init_chat_model(
        "gemini-3.1-flash-lite",
        model_provider="google_genai",
        api_key=GEMINI_API_KEY,
        temperature=0,
    )

    for index, record in enumerate(records, start=1):
        record_id = record["id"]

        print(f"\nEvaluating {index}/{len(records)}: {record_id}")

        existing = results_by_id.get(record_id, {})


        try:
            await evaluate_record(
                record,
                existing,
                chat_model,
                metrics,
                results_by_id,
                records,
            )

        except Exception as error:
            print(f"Failed {record_id}: {error}")

            failed_result = results_by_id.get(record_id, {
                "id": record_id,
                "question": record["question"],
                "source": record["source"],
                "page": record["page"],
                "ground_truth": record["ground_truth"],
                "reference_context": record["reference_context"],
                "metrics": {},
            })

            failed_result["record_error"] = str(error)
            results_by_id[record_id] = failed_result

            save_results(records, results_by_id)

    save_results(records, results_by_id)

    print("\nEvaluation run completed.")
    print("Results saved to:", OUTPUT_PATH)

    final_results = [
        results_by_id[record["id"]]
        for record in records
        if record["id"] in results_by_id
    ]

    for metric_name in METRIC_NAMES:
        valid_scores = [
            item.get("metrics", {}).get(metric_name, {}).get("score")
            for item in final_results
            if isinstance(
                item.get("metrics", {}).get(metric_name, {}).get("score"),
                (int, float),
            )
        ]

        average = (
            sum(valid_scores) / len(valid_scores)
            if valid_scores
            else None
        )

        print(
            f"{metric_name}: {average} "
            f"({len(valid_scores)}/{len(records)} successful)"
        )


if __name__ == "__main__":
    asyncio.run(run_evaluation(limit=2))
