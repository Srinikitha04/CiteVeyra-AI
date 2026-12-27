import argparse
import sys

import step21_hybrid_rag as hybrid


GENERATION_LIMIT = 768
VERIFICATION_LIMIT = 384
CONTEXT_SIZE = 8192
PROMPT_BYTE_BUDGET = 6500


original_chat = hybrid.chat
original_save_json = hybrid.save_json


def configure():

    hybrid.GENERATION_LIMIT = GENERATION_LIMIT

    hybrid.VERIFICATION_LIMIT = VERIFICATION_LIMIT

    hybrid.CONTEXT_SIZE = CONTEXT_SIZE

    hybrid.PROMPT_BYTE_BUDGET = PROMPT_BYTE_BUDGET


def checked_chat(session, payload):

    options = payload["options"]

    limit = options["num_predict"]

    context_size = options["num_ctx"]

    if limit == GENERATION_LIMIT:

        operation = "answer_generation"

    elif limit == VERIFICATION_LIMIT:

        operation = "answer_verification"

    else:

        raise RuntimeError(
            f"Unexpected output token limit: {limit}"
        )

    hybrid.require(
        context_size == CONTEXT_SIZE,
        "Context size mismatch"
    )

    try:

        return original_chat(
            session,
            payload
        )

    except Exception as exc:

        raise RuntimeError(
            f"{operation} failed "
            f"(token limit={limit}): {exc}"
        ) from exc


def save_annotated_summary(path, value):

    if path.name == "hybrid_rag_summary.json":

        value["substep"] = "21A"

        value["experiment"] = (
            "Hybrid RAG execution stability correction"
        )

        value["generation_limit"] = (
            GENERATION_LIMIT
        )

        value["verification_limit"] = (
            VERIFICATION_LIMIT
        )

        value["previous_generation_limit"] = 384

        value["previous_verification_limit"] = 192

        value["original_step21_script_modified"] = False

        value["previous_experiment_preserved"] = True

        value["retrieval_configuration_changed"] = False

        value["semantic_accuracy_proven"] = False

    original_save_json(
        path,
        value
    )


def controlled_tests():

    configure()

    checks = hybrid.tests()

    additional_checks = {

        "generation_limit_increased":
            hybrid.GENERATION_LIMIT == 768,

        "verification_limit_increased":
            hybrid.VERIFICATION_LIMIT == 384,

        "context_size_preserved":
            hybrid.CONTEXT_SIZE == 8192,

        "retrieval_candidates_preserved":
            hybrid.CANDIDATE_K == 20,

        "rrf_constant_preserved":
            hybrid.RRF_K == 60,

        "context_passage_limit_preserved":
            hybrid.MAX_PASSAGES == 5,

        "context_budget_preserved":
            hybrid.PROMPT_BYTE_BUDGET == 6500,

        "source_row_count_preserved":
            hybrid.EXPECTED_ROWS == 10442,

        "native_text_strategy_preserved":
            hybrid.STRATEGY == "fixed_words",

        "same_local_llm_preserved":
            hybrid.MODEL == "qwen2.5:1.5b",

        "generation_budget_within_context":
            GENERATION_LIMIT < CONTEXT_SIZE,

        "verification_budget_within_context":
            VERIFICATION_LIMIT < CONTEXT_SIZE
    }

    print("\nSTEP 21A STABILITY TESTS")

    for name, passed in additional_checks.items():

        print(
            "PASS" if passed else "FAIL",
            "-",
            name
        )

    hybrid.require(
        all(additional_checks.values()),
        "Step 21A stability tests failed"
    )

    return {
        **checks,
        **additional_checks
    }


def main():

    print("=" * 60)

    print("DOCUMIND AI")

    print("STEP 21A - HYBRID RAG STABILITY CORRECTION")

    print("=" * 60)

    checks = controlled_tests()

    print("\nCORRECTED CONFIGURATION")

    print("Model:", hybrid.MODEL)

    print("Indexed chunks:", hybrid.EXPECTED_ROWS)

    print("Context size:", CONTEXT_SIZE)

    print("Generation limit:", GENERATION_LIMIT)

    print("Verification limit:", VERIFICATION_LIMIT)

    print("Retrieval candidates:", hybrid.CANDIDATE_K)

    print("RRF constant:", hybrid.RRF_K)

    print("Maximum passages:", hybrid.MAX_PASSAGES)

    print("\nOriginal Step 21 results will be preserved.")

    print("Both dense and hybrid systems will be rerun.")

    print("Held-out questions will not be used.")

    hybrid.chat = checked_chat

    def annotated_save(path, value):

        if path.name == "hybrid_rag_summary.json":

            value["controlled_tests"] = checks

        save_annotated_summary(
            path,
            value
        )

    hybrid.save_json = annotated_save

    try:

        hybrid.main()

    finally:

        hybrid.chat = original_chat

        hybrid.save_json = original_save_json


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            controlled_tests()

            print(
                "\nALL CONTROLLED TESTS PASSED"
            )

        else:

            main()

    except Exception as exc:

        print(
            "\nSTEP 21A STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)