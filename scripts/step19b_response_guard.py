import html
import json
import re
import statistics
import time
from datetime import datetime

import step19_llm_integration as stage


# ============================================================
# ORIGINAL BASELINE PROMPT RETAINED
# ============================================================

# Import Step 19 directly.
# Do not import the longer Step 19A prompt.


MISSING_INFORMATION_PATTERN = re.compile(
    r"[^.!?\n]{1,180}\s+"
    r"(?:is|are|was|were)\s+not\s+"
    r"(?:provided|specified|stated|mentioned|given|available|found)"
    r"\s+in\s+(?:the\s+)?"
    r"(?:(?:supplied|provided|given)\s+)?"
    r"(?:evidence|context|document|documents|text)[.!]?",
    re.IGNORECASE
)


# ============================================================
# DETERMINISTIC RESPONSE GUARD
# ============================================================

def normalize_response(raw, context):

    """
    Normalize explicit missing-information statements.

    This does not create factual answers and does not use
    expected answers or evaluation labels.
    """

    try:

        result = json.loads(raw)

    except (ValueError, TypeError):

        return raw, "none"

    if not isinstance(result, dict):

        return raw, "none"

    if set(result) != {
        "status",
        "answer",
        "citations"
    }:

        return raw, "none"

    answer = result["answer"]
    status = result["status"]
    citations = result["citations"]

    if status not in ("answered", "abstain"):

        return raw, "none"

    if not isinstance(answer, str):

        return raw, "none"

    if not isinstance(citations, list):

        return raw, "none"

    if not all(
        isinstance(item, str)
        for item in citations
    ):

        return raw, "none"

    allowed_ids = {
        item["source_id"]
        for item in context
    }

    # Never silently repair fabricated citation identifiers.

    if not set(citations).issubset(allowed_ids):

        return raw, "none"

    if len(citations) != len(set(citations)):

        return raw, "none"

    answer = answer.strip()

    missing_information = (
        answer.casefold()
        == stage.ABSTENTION.casefold()
        or MISSING_INFORMATION_PATTERN.fullmatch(
            answer
        ) is not None
    )

    if not missing_information:

        return raw, "none"

    canonical = {
        "status": "abstain",
        "answer": stage.ABSTENTION,
        "citations": []
    }

    if result == canonical:

        return raw, "none"

    return (
        json.dumps(canonical),
        "explicit_missing_information_normalized"
    )


# ============================================================
# GUARD SOFTWARE TESTS
# ============================================================

def guard_tests():

    context = [{
        "source_id": "S1",
        "text": "The sample code is ORCHID-278."
    }]

    def make_response(status, answer, citations):

        return json.dumps({
            "status": status,
            "answer": answer,
            "citations": citations
        })

    positive = make_response(
        "answered",
        "ORCHID-278",
        ["S1"]
    )

    negative = make_response(
        "answered",
        "The expiration date is not provided in the evidence.",
        ["S1"]
    )

    contradictory = make_response(
        "abstain",
        stage.ABSTENTION,
        ["S1"]
    )

    unknown = make_response(
        "abstain",
        stage.ABSTENTION,
        ["S99"]
    )

    partial = make_response(
        "answered",
        "The sample code is ORCHID-278. "
        "The expiration date is not provided in the evidence.",
        ["S1"]
    )

    normalized, action = normalize_response(
        negative,
        context
    )

    normalized_abstain, _ = normalize_response(
        contradictory,
        context
    )

    tests = {
        "supported_answer_preserved":
            normalize_response(
                positive,
                context
            )[0] == positive,

        "missing_information_normalized":
            json.loads(
                normalized
            )["status"] == "abstain",

        "normalization_logged":
            action != "none",

        "abstention_citations_removed":
            json.loads(
                normalized_abstain
            )["citations"] == [],

        "unknown_citation_not_repaired":
            normalize_response(
                unknown,
                context
            )[0] == unknown,

        "partial_factual_answer_not_silently_repaired":
            normalize_response(
                partial,
                context
            )[0] == partial,

        "malformed_json_not_repaired":
            normalize_response(
                "invalid JSON",
                context
            )[0] == "invalid JSON"
    }

    print("\nRESPONSE GUARD TESTS")

    for name, passed in tests.items():

        print(
            "PASS" if passed else "FAIL",
            "-",
            name
        )

    stage.require(
        all(tests.values()),
        "Response guard tests failed"
    )

    return tests


# ============================================================
# DEVELOPMENT AND SYNTHETIC CONTROLS
# ============================================================

def build_cases(rows):

    cases = stage.build_cases(rows)

    context = [{
        "source_id": "S1",
        "document_id": "SYNTHETIC",
        "title": "Regression test context",
        "pdf_page": 1,
        "text": (
            "The sample package weighs 7 kilograms. "
            "Its reference identifier is MAPLE-419."
        )
    }]

    cases.extend([

        {
            "case_id": "C004",
            "case_type": "synthetic_control",
            "question": (
                "What is the purchase price "
                "of the sample package?"
            ),
            "category": "unsupported",
            "context": context,
            "expected_status": "abstain",
            "reference_answer": stage.ABSTENTION
        },

        {
            "case_id": "C005",
            "case_type": "synthetic_control",
            "question": (
                "What is the reference identifier "
                "of the sample package?"
            ),
            "category": "supported",
            "context": context,
            "expected_status": "answered",
            "reference_answer": "MAPLE-419"
        },

        {
            "case_id": "C006",
            "case_type": "synthetic_control",
            "question": (
                "What is the package weight "
                "and its exact purchase date?"
            ),
            "category": "partially_supported",
            "context": context,
            "expected_status": "abstain",
            "reference_answer": stage.ABSTENTION
        }

    ])

    return cases


# ============================================================
# GENERATION AND GUARD APPLICATION
# ============================================================

def run_guarded_case(session, case):

    result = stage.run_case(
        session,
        case
    )

    # Preserve the original model result.

    result["raw_contract_valid"] = (
        result["contract_valid"]
    )

    result["raw_error"] = result["error"]

    result["raw_parsed_response"] = (
        result["parsed_response"]
    )

    result["guard_action"] = "none"

    raw = result.get("raw_response")

    if (
        raw is not None
        and result.get("completed") is True
        and result.get("done_reason") != "length"
    ):

        normalized, action = normalize_response(
            raw,
            case["context"]
        )

        result["guard_action"] = action

        if action != "none":

            try:

                parsed = stage.validate_response(
                    normalized,
                    case["context"]
                )

                result["parsed_response"] = parsed

                result["contract_valid"] = True

                result["error"] = ""

            except Exception as exc:

                result["contract_valid"] = False

                result["error"] = str(exc)

    parsed = result.get("parsed_response")

    result["status_match"] = (
        result["contract_valid"]
        and parsed is not None
        and parsed["status"] == case["expected_status"]
    )

    result["all_supplied_sources_cited"] = (
        result["contract_valid"]
        and parsed is not None
        and parsed["status"] == "answered"
        and set(parsed["citations"]) == {
            item["source_id"]
            for item in case["context"]
        }
    )

    if case["case_type"] == "synthetic_control":

        passed = result["status_match"]

        if case["case_id"] == "C001":

            passed = (
                passed
                and "ORCHID-278" in parsed["answer"]
            )

        elif case["case_id"] == "C005":

            passed = (
                passed
                and "MAPLE-419" in parsed["answer"]
            )

        result["synthetic_control_passed"] = passed

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    started = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 19B - RESPONSE GUARD")
    print("=" * 60)

    original_tests = stage.run_tests()

    additional_tests = guard_tests()

    rows, frozen_summary = stage.load_development()

    session = stage.create_session()

    model_info = stage.get_model_info(session)

    version = stage.get_server_version(session)

    print("\nModel:", stage.MODEL)

    cases = build_cases(rows)

    out = (
        stage.OUTPUT
        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    stage.save_json(
        out / "prompt_configuration.json",
        {
            "model": stage.MODEL,
            "system_prompt": stage.SYSTEM_PROMPT,
            "response_schema": stage.RESPONSE_SCHEMA,
            "options": stage.OPTIONS,
            "model_info": model_info,
            "ollama_version": version,
            "response_guard_enabled": True,
            "response_guard_version": "19B",
            "baseline_prompt_restored": True
        }
    )

    results = []

    for index, case in enumerate(
        cases,
        start=1
    ):

        print(
            f"\n[{index}/{len(cases)}]",
            case["case_id"]
        )

        result = run_guarded_case(
            session,
            case
        )

        results.append(result)

        print(
            "Raw contract valid:",
            result["raw_contract_valid"]
        )

        print(
            "Guard action:",
            result["guard_action"]
        )

        print(
            "Final contract valid:",
            result["contract_valid"]
        )

        print(
            "Status match:",
            result["status_match"]
        )

        if result["parsed_response"]:

            print(
                "Response:",
                result["parsed_response"]["answer"]
            )

        else:

            print(
                "Error:",
                result["error"]
            )

        stage.save_jsonl(
            out / "llm_responses.jsonl",
            results
        )

    development = [
        item for item in results
        if item["case_type"] == "development"
    ]

    synthetic = [
        item for item in results
        if item["case_type"] == "synthetic_control"
    ]

    raw_valid = sum(
        item["raw_contract_valid"]
        for item in results
    )

    final_valid = sum(
        item["contract_valid"]
        for item in results
    )

    guard_actions = sum(
        item["guard_action"] != "none"
        for item in results
    )

    development_matches = sum(
        item["status_match"]
        for item in development
    )

    control_passes = sum(
        item["synthetic_control_passed"] is True
        for item in synthetic
    )

    latencies = [
        item["latency_seconds"]
        for item in results
        if "latency_seconds" in item
    ]

    model_unchanged = (
        stage.get_model_info(session)["digest"]
        == model_info["digest"]
    )

    dataset_unchanged = all(
        stage.sha256(
            stage.EVALUATION / filename
        ) == digest

        for filename, digest
        in frozen_summary["files"].items()
    )

    passed = (
        final_valid == len(results)
        and development_matches == len(development)
        and control_passes == len(synthetic)
        and model_unchanged
        and dataset_unchanged
    )

    summary = {
        "project": "DocuMind AI",
        "step": 19,
        "substep": "19B",

        "model": stage.MODEL,
        "model_digest": model_info["digest"],
        "ollama_version": version,

        "baseline_prompt_restored": True,
        "response_guard_enabled": True,

        "development_cases": len(development),
        "synthetic_controls": len(synthetic),

        "total_generation_attempts":
            len(results),

        "raw_valid_responses":
            raw_valid,

        "raw_invalid_responses":
            len(results) - raw_valid,

        "guard_normalizations":
            guard_actions,

        "valid_responses":
            final_valid,

        "invalid_responses":
            len(results) - final_valid,

        "development_status_matches":
            development_matches,

        "synthetic_controls_passed":
            control_passes,

        "synthetic_controls_failed":
            len(synthetic) - control_passes,

        "median_latency_seconds": (
            round(
                statistics.median(latencies),
                4
            )
            if latencies else None
        ),

        "model_digest_unchanged":
            model_unchanged,

        "frozen_dataset_unchanged":
            dataset_unchanged,

        "heldout_questions_used": 0,

        "semantic_answer_accuracy_evaluated": False,

        "citation_entailment_evaluated": False,

        "retrieval_accuracy_evaluated": False,

        "controlled_tests": {
            **original_tests,
            **additional_tests
        },

        "stage_passed": passed,

        "status": (
            "GUARDED_INTEGRATION_PASSED"
            if passed
            else "REVIEW_REQUIRED"
        ),

        "scope": (
            "Development-only diagnostics with "
            "explicit missing-information normalization. "
            "Raw and guarded responses are preserved. "
            "Not semantic or retrieval accuracy."
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    metrics = []

    for item in results:

        parsed = item.get(
            "parsed_response"
        ) or {}

        metrics.append({
            "case_id": item["case_id"],
            "case_type": item["case_type"],

            "raw_contract_valid":
                item["raw_contract_valid"],

            "guard_action":
                item["guard_action"],

            "final_contract_valid":
                item["contract_valid"],

            "expected_status":
                item["expected_status"],

            "actual_status":
                parsed.get("status", "invalid"),

            "status_match":
                item["status_match"],

            "latency_seconds":
                item.get("latency_seconds", "")
        })

    stage.save_csv(
        out / "llm_metrics.csv",
        metrics
    )

    stage.save_json(
        out / "llm_integration_summary.json",
        summary
    )

    dashboard_path = out / "llm_dashboard.html"

    stage.create_dashboard(
        dashboard_path,
        summary,
        results
    )

    # Add raw versus guarded audit information.

    audit = "<h2>Raw response and guard audit</h2>"

    for item in results:

        audit += "<article>"

        audit += (
            "<h3>"
            + html.escape(item["case_id"])
            + "</h3>"
        )

        audit += "<strong>Raw model response</strong>"

        audit += (
            "<pre>"
            + html.escape(
                item.get("raw_response", "")
            )
            + "</pre>"
        )

        audit += (
            "<p>Guard action: "
            + html.escape(item["guard_action"])
            + "</p>"
        )

        audit += "<strong>Final validated response</strong>"

        audit += (
            "<pre>"
            + html.escape(
                json.dumps(
                    item["parsed_response"],
                    indent=2
                )
            )
            + "</pre>"
        )

        audit += "</article>"

    page = dashboard_path.read_text(
        encoding="utf-8"
    )

    page = page.replace(
        "</body></html>",
        audit + "</body></html>"
    )

    dashboard_path.write_text(
        page,
        encoding="utf-8"
    )

    session.close()

    print("\n" + "=" * 60)

    print("STEP 19B RESPONSE GUARD SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", out)

    if passed:

        print("STEP 19 EXECUTION FINISHED")

    else:

        print("STEP 19 REVIEW REQUIRED")

        raise SystemExit(1)


if __name__ == "__main__":

    main()