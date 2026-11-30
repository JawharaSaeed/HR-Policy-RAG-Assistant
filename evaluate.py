
from pathlib import Path
import json
import csv
import re
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from rag_engine import HRPolicyRAG


# -----------------------------------------
# Configuration
# -----------------------------------------

PDF_PATH = (
    BASE_DIR
    / "sample_documents"
    / "sample_company_hr_policies.pdf"
)

DATASET_PATH = BASE_DIR / "evaluation_dataset.json"
RESULTS_PATH = BASE_DIR / "evaluation_results.csv"

# Isolated database: never uses the app's .chroma_db
EVALUATION_DB = BASE_DIR / ".evaluation_chroma_db"

TOP_K = 3
MAX_DISTANCE = 0.50


# -----------------------------------------
# Text helpers
# -----------------------------------------

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def contains_any(text, alternatives):
    normalized_text = normalize(text)

    return any(
        normalize(phrase) in normalized_text
        for phrase in alternatives
    )


def all_fact_groups_found(text, fact_groups):
    """
    Every fact group must have at least one matching alternative.
    """

    if not fact_groups:
        return False

    return all(
        contains_any(text, group)
        for group in fact_groups
    )


# -----------------------------------------
# Answer evaluation
# -----------------------------------------

def evaluate_answer(answer, test, grounded):
    if test["should_abstain"]:
        abstention_message_found = contains_any(
            answer,
            [
                "does not provide this information",
                "could not identify an exact supporting sentence"
            ]
        )

        return (
            not grounded
            and abstention_message_found
        )

    return all_fact_groups_found(
        answer,
        test["fact_groups"]
    )


# -----------------------------------------
# Retrieval evaluation
# -----------------------------------------

def evaluate_retrieval(retrieved, test):
    if test["should_abstain"]:
        return None

    # Check the actual expected facts, not just the section name.
    retrieved_text = " ".join(
        chunk.text for chunk in retrieved
    )

    return all_fact_groups_found(
        retrieved_text,
        test["fact_groups"]
    )


# -----------------------------------------
# Main evaluation
# -----------------------------------------

def main():

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Policy PDF not found: {PDF_PATH}"
        )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        tests = json.load(file)

    print("\nHR POLICY RAG - EVALUATION")
    print("=" * 55)

    print(f"Questions: {len(tests)}")
    print(f"Top K: {TOP_K}")
    print(f"Distance threshold: {MAX_DISTANCE}")
    print("-" * 55)

    # Persistent isolated directory avoids Windows SQLite
    # file-lock errors caused by deleting an open temp database.
    EVALUATION_DB.mkdir(exist_ok=True)

    rag = HRPolicyRAG(
        persist_dir=str(EVALUATION_DB)
    )

    pdf_bytes = PDF_PATH.read_bytes()

    chunk_count = rag.index_pdf(
        pdf_bytes,
        PDF_PATH.name
    )

    print(f"Indexed passages: {chunk_count}")
    print("-" * 55)

    results = []

    for test in tests:

        question = test["question"]

        try:
            result = rag.answer(
                question,
                top_k=TOP_K,
                max_distance=MAX_DISTANCE
            )

            answer = result["answer"]
            retrieved = result["retrieved"]
            grounded = result["grounded"]

            retrieval_hit = evaluate_retrieval(
                retrieved,
                test
            )

            answer_correct = evaluate_answer(
                answer,
                test,
                grounded
            )

            if test["should_abstain"]:
                abstention_correct = (
                    not grounded and answer_correct
                )
            else:
                abstention_correct = None

            # Overall status:
            # Supported questions need correct retrieval and answer.
            # Unsupported questions need correct abstention.

            if test["should_abstain"]:
                passed = abstention_correct
            else:
                passed = (
                    retrieval_hit is True
                    and answer_correct
                )

            status = "PASS" if passed else "FAIL"

            retrieved_text = " ".join(
                chunk.text for chunk in retrieved
            )

            results.append({
                "id": test["id"],
                "question": question,
                "expected_abstention": test["should_abstain"],
                "retrieval_hit": retrieval_hit,
                "answer_correct": answer_correct,
                "abstention_correct": abstention_correct,
                "status": status,
                "answer": answer,
                "retrieved_evidence": retrieved_text
            })

            print(
                f"\n[{status}] Q{test['id']}: {question}"
            )
            print(f"Answer: {answer}")
            print(f"Retrieval hit: {retrieval_hit}")
            print(f"Answer correct: {answer_correct}")

            if test["should_abstain"]:
                print(
                    f"Abstention correct: {abstention_correct}"
                )

        except Exception as exc:

            print(
                f"\n[ERROR] Q{test['id']}: {exc}"
            )

            results.append({
                "id": test["id"],
                "question": question,
                "expected_abstention": test["should_abstain"],
                "retrieval_hit": False if not test["should_abstain"] else None,
                "answer_correct": False,
                "abstention_correct": False if test["should_abstain"] else None,
                "status": "ERROR",
                "answer": str(exc),
                "retrieved_evidence": ""
            })

    # -----------------------------------------
    # Calculate metrics
    # -----------------------------------------

    supported = [
        row for row in results
        if row["expected_abstention"] is False
        and row["status"] != "ERROR"
    ]

    unsupported = [
        row for row in results
        if row["expected_abstention"] is True
        and row["status"] != "ERROR"
    ]

    retrieval_hits = [
        row for row in supported
        if row["retrieval_hit"] is True
    ]

    correct_answers = [
        row for row in supported
        if row["answer_correct"] is True
    ]

    correct_abstentions = [
        row for row in unsupported
        if row["abstention_correct"] is True
    ]

    def percentage(numerator, denominator):
        if denominator == 0:
            return 0.0

        return numerator / denominator * 100

    retrieval_rate = percentage(
        len(retrieval_hits),
        len(supported)
    )

    answer_accuracy = percentage(
        len(correct_answers),
        len(supported)
    )

    abstention_accuracy = percentage(
        len(correct_abstentions),
        len(unsupported)
    )

    passed_tests = sum(
        row["status"] == "PASS"
        for row in results
    )

    # -----------------------------------------
    # Print final report
    # -----------------------------------------

    print("\n")
    print("=" * 55)
    print("FINAL EVALUATION RESULTS")
    print("=" * 55)

    print(
        f"Retrieval Hit Rate@{TOP_K}: "
        f"{retrieval_rate:.2f}% "
        f"({len(retrieval_hits)}/{len(supported)})"
    )

    print(
        f"Answer Accuracy: "
        f"{answer_accuracy:.2f}% "
        f"({len(correct_answers)}/{len(supported)})"
    )

    print(
        f"Abstention Accuracy: "
        f"{abstention_accuracy:.2f}% "
        f"({len(correct_abstentions)}/{len(unsupported)})"
    )

    print(
        f"Overall Passed Tests: "
        f"{passed_tests}/{len(results)}"
    )

    # -----------------------------------------
    # Save CSV report
    # -----------------------------------------

    fieldnames = [
        "id",
        "question",
        "expected_abstention",
        "retrieval_hit",
        "answer_correct",
        "abstention_correct",
        "status",
        "answer",
        "retrieved_evidence"
    ]

    with open(
        RESULTS_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(
        f"\nDetailed report saved to: {RESULTS_PATH}"
    )

    print(
        f"Evaluation database: {EVALUATION_DB}"
    )


if __name__ == "__main__":
    main()
