import argparse
import copy
import sys

import step22_advanced_rag as advanced
import step21a_hybrid_rag_stability as stable
import step21_hybrid_rag as hybrid


ORIGINAL_CHAT = stable.original_chat

ORIGINAL_CHECKED_CHAT = stable.checked_chat

ORIGINAL_SAVE_JSON = advanced.save_json

MAX_ATTEMPTS = 3

ATTEMPT_LOG = []


def operation_name(limit):

    if limit == stable.GENERATION_LIMIT:

        return "answer_generation"

    if limit == stable.VERIFICATION_LIMIT:

        return "answer_verification"

    raise RuntimeError(
        f"Unexpected initial token limit: {limit}"
    )


def retry_schedule(payload):

    initial = copy.deepcopy(payload)

    second = copy.deepcopy(payload)

    third = copy.deepcopy(payload)

    second["options"]["seed"] = 43

    third["options"]["seed"] = 44

    original_limit = (
        payload["options"]["num_predict"]
    )

    if original_limit == stable.GENERATION_LIMIT:

        third["options"]["num_predict"] = 1024

    elif original_limit == stable.VERIFICATION_LIMIT:

        third["options"]["num_predict"] = 512

    else:

        raise RuntimeError(
            "Unexpected generation configuration"
        )

    return [
        initial,
        second,
        third
    ]


def execute_with_retry(
    session,
    payload,
    chat_function,
    attempt_log
):

    initial_limit = (
        payload["options"]["num_predict"]
    )

    operation = operation_name(
        initial_limit
    )

    schedule = retry_schedule(
        payload
    )

    last_error = None

    for attempt, request in enumerate(
        schedule,
        start=1
    ):

        options = request["options"]

        limit = options["num_predict"]

        seed = options["seed"]

        event = {
            "operation": operation,
            "attempt": attempt,
            "token_limit": limit,
            "seed": seed,
            "status": None,
            "error": None
        }

        try:

            hybrid.require(
                hybrid.prompt_bytes(request)
                <= hybrid.PROMPT_BYTE_BUDGET,
                "Retry prompt exceeds budget"
            )

            result = chat_function(
                session,
                request
            )

            event["status"] = "success"

            attempt_log.append(event)

            if attempt > 1:

                print(
                    "RECOVERED:",
                    operation,
                    "| attempt:",
                    attempt,
                    "| tokens:",
                    limit,
                    flush=True
                )

            result["attempts_used"] = attempt

            result["retry_recovered"] = (
                attempt > 1
            )

            return result

        except Exception as exc:

            last_error = str(exc)

            event["status"] = "failed"

            event["error"] = last_error

            attempt_log.append(event)

            retryable = (
                "LLM output reached generation limit"
                in last_error
            )

            if (
                not retryable
                or attempt == MAX_ATTEMPTS
            ):

                raise RuntimeError(
                    f"{operation} failed after "
                    f"{attempt} attempt(s): "
                    f"{last_error}"
                ) from exc

            print(
                "RETRY:",
                operation,
                "| attempt:",
                attempt,
                "| reason:",
                last_error,
                flush=True
            )

    raise RuntimeError(
        last_error or "Generation failed"
    )


def robust_chat(session, payload):

    return execute_with_retry(
        session,
        payload,
        ORIGINAL_CHAT,
        ATTEMPT_LOG
    )


def controlled_tests():

    checks = advanced.tests()

    sample = {
        "model": hybrid.MODEL,
        "messages": [
            {
                "role": "user",
                "content": "Synthetic test"
            }
        ],
        "options": {
            "seed": 42,
            "num_ctx": 8192,
            "num_predict": 768,
            "temperature": 0
        }
    }

    schedule = retry_schedule(
        sample
    )

    calls = []

    events = []

    def simulated_chat(session, payload):

        calls.append(
            payload["options"]["seed"]
        )

        if len(calls) == 1:

            raise RuntimeError(
                "LLM output reached generation limit"
            )

        return {
            "raw_response": "Synthetic response"
        }

    recovered = execute_with_retry(
        None,
        sample,
        simulated_chat,
        events
    )

    failed_attempts = []

    def always_fails(session, payload):

        raise RuntimeError(
            "LLM output reached generation limit"
        )

    bounded_retry_passed = False

    try:

        execute_with_retry(
            None,
            sample,
            always_fails,
            failed_attempts
        )

    except RuntimeError:

        bounded_retry_passed = (
            len(failed_attempts)
            == MAX_ATTEMPTS
        )

    non_retry_events = []

    def invalid_response(session, payload):

        raise RuntimeError(
            "Invalid response contract"
        )

    invalid_rejected = False

    try:

        execute_with_retry(
            None,
            sample,
            invalid_response,
            non_retry_events
        )

    except RuntimeError:

        invalid_rejected = (
            len(non_retry_events) == 1
        )

    verify_payload = copy.deepcopy(
        sample
    )

    verify_payload["options"]["num_predict"] = 384

    verification_schedule = retry_schedule(
        verify_payload
    )

    additional = {
        "maximum_three_attempts":
            len(schedule) == 3,

        "initial_configuration_preserved":
            schedule[0] == sample,

        "original_payload_unchanged":
            sample["options"]["seed"] == 42
            and sample["options"]["num_predict"] == 768,

        "retry_seed_changes":
            schedule[1]["options"]["seed"] == 43,

        "final_generation_budget":
            schedule[2]["options"]["num_predict"] == 1024,

        "final_verification_budget":
            verification_schedule[2]["options"]["num_predict"] == 512,

        "generation_limit_recovery":
            recovered["retry_recovered"] is True,

        "recovered_attempt_count":
            recovered["attempts_used"] == 2,

        "failed_attempt_logged":
            events[0]["status"] == "failed",

        "successful_retry_logged":
            events[1]["status"] == "success",

        "retry_limit_enforced":
            bounded_retry_passed,

        "unrelated_error_not_retried":
            invalid_rejected
    }

    print("\nSTEP 22A CONTROLLED TESTS")

    for label, passed in additional.items():

        print(
            "PASS" if passed else "FAIL",
            "-",
            label
        )

    hybrid.require(
        all(additional.values()),
        "Step 22A retry tests failed"
    )

    return {
        **checks,
        **additional
    }


def main():

    print("=" * 60)

    print("DOCUMIND AI")

    print("STEP 22A - GENERATION STABILITY")

    print("=" * 60)

    stable.configure()

    checks = controlled_tests()

    ATTEMPT_LOG.clear()

    stable.checked_chat = robust_chat

    def save_annotated_summary(path, summary):

        if (
            path.name
            == "advanced_rag_summary.json"
        ):

            failed_attempts = sum(
                row["status"] == "failed"
                for row in ATTEMPT_LOG
            )

            recovered_calls = sum(
                row["status"] == "success"
                and row["attempt"] > 1
                for row in ATTEMPT_LOG
            )

            summary.update({
                "substep": "22A",
                "retry_policy_enabled": True,
                "max_attempts_per_call": MAX_ATTEMPTS,
                "retry_trigger": "LLM output length limit",
                "total_llm_attempts": len(ATTEMPT_LOG),
                "failed_llm_attempts": failed_attempts,
                "calls_recovered_by_retry": recovered_calls,
                "same_retry_policy_for_both_methods": True,
                "original_step22_results_preserved": True,
                "controlled_tests": checks
            })

            hybrid.save_csv(
                path.parent / "generation_attempt_log.csv",
                ATTEMPT_LOG
            )

            hybrid.save_jsonl(
                path.parent / "generation_attempt_log.jsonl",
                ATTEMPT_LOG
            )

        ORIGINAL_SAVE_JSON(
            path,
            summary
        )

    advanced.save_json = (
        save_annotated_summary
    )

    try:

        advanced.main()

    finally:

        stable.checked_chat = (
            ORIGINAL_CHECKED_CHAT
        )

        hybrid.chat = ORIGINAL_CHAT

        advanced.save_json = (
            ORIGINAL_SAVE_JSON
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            stable.configure()

            controlled_tests()

            print(
                "\nALL CONTROLLED TESTS PASSED"
            )

        else:

            main()

    except Exception as exc:

        print(
            "\nSTEP 22A STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)