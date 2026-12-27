import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import step19_llm_integration as stage
import step19d_answer_completeness as verifier


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

PREVIOUS_RUN = (
    ROOT / "outputs" / "answer_completeness"
    / "run_20261225_171257_695253"
)

OUTPUT = ROOT / "outputs" / "llm_integration_final"

MODEL = "qwen2.5:1.5b"

EXPECTED_DIGEST = (
    "65ec06548149b04c096a120e4a6da9d401"
    "7ea809c91734ea5631e89f96ddc57b"
)

ABSTENTION = "Insufficient evidence."

STOP_WORDS = {

    "what", "is", "are", "was", "were",

    "the", "a", "an", "of", "in", "on",

    "its", "it", "and", "or", "for",

    "to", "from", "by", "with",

    "please", "exact", "given", "provide"
}

WORD_ALIASES = {

    "weigh": "weight",

    "weighs": "weight",

    "weighed": "weight",

    "weighing": "weight",

    "weights": "weight"
}


# ==========================================================
# UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_jsonl(path):

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_json(path, data):

    path.write_text(

        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def abstain():

    return {

        "status": "abstain",

        "answer": ABSTENTION,

        "citations": []
    }


# ==========================================================
# QUESTION AND EVIDENCE NORMALIZATION
# ==========================================================

def tokenize(text):

    words = re.findall(

        r"[a-z0-9]+",

        text.casefold()
    )

    normalized = set()

    for word in words:

        if word in STOP_WORDS:

            continue

        word = WORD_ALIASES.get(
            word,
            word
        )

        normalized.add(word)

    return normalized


def numeric_tokens(text):

    text = re.sub(

        r"(?<=\d),(?=\d{3}\b)",

        "",

        text
    )

    return set(
        re.findall(

            r"\d+(?:\.\d+)?",

            text
        )
    )


def is_direct_lookup(question):

    return bool(

        re.match(

            r"^\s*what\s+(is|are|was|were)\b",

            question,

            flags=re.IGNORECASE
        )
    )


def evidence_text(context):

    return "\n".join(

        item["text"]

        for item in context

        if isinstance(item.get("text"), str)
    )


def cited_context(context, answer):

    citation_ids = set(
        answer["citations"]
    )

    return [

        source

        for source in context

        if source["source_id"] in citation_ids
    ]


# ==========================================================
# DETERMINISTIC EVIDENCE COVERAGE
# ==========================================================

def coverage_report(question, context):

    direct_lookup = is_direct_lookup(
        question
    )

    required = tokenize(question)

    available = tokenize(
        evidence_text(context)
    )

    missing = sorted(
        required - available
    )

    if not context:

        return {

            "direct_lookup": direct_lookup,

            "passed": False,

            "missing_terms": sorted(required),

            "reason": "No evidence supplied."
        }

    if not direct_lookup:

        return {

            "direct_lookup": False,

            "passed": True,

            "missing_terms": [],

            "reason":
                "Literal lookup guard not applicable. "
                "Model-assisted verification required."
        }

    return {

        "direct_lookup": True,

        "passed": not missing,

        "required_terms": sorted(required),

        "missing_terms": missing,

        "reason":

            "All literal question terms present."

            if not missing

            else "Requested terms absent from evidence: "
            + ", ".join(missing)
    }


def screen_answer(question, context, answer):

    if answer["status"] == "abstain":

        return answer, {

            "action": "preserve_abstention",

            "reason":
                "Earlier stage already abstained."
        }

    sources = cited_context(
        context,
        answer
    )

    if not sources:

        return abstain(), {

            "action": "blocked",

            "reason": "No cited evidence available."
        }

    coverage = coverage_report(

        question,

        sources
    )

    if not coverage["passed"]:

        return abstain(), {

            "action": "blocked_missing_terms",

            **coverage
        }

    if coverage["direct_lookup"]:

        answer_numbers = numeric_tokens(
            answer["answer"]
        )

        source_numbers = numeric_tokens(
            evidence_text(sources)
        )

        unsupported_numbers = sorted(

            answer_numbers - source_numbers
        )

        if unsupported_numbers:

            return abstain(), {

                "action": "blocked_numeric_mismatch",

                "unsupported_numbers":
                    unsupported_numbers,

                "reason":
                    "Answer contains numerical values "
                    "absent from cited evidence."
            }

    return answer, {

        "action": "preserved",

        **coverage
    }


# ==========================================================
# CONTROLLED SOFTWARE TESTS
# ==========================================================

def make_source(text, source_id="S1"):

    return {

        "source_id": source_id,

        "document_id": "SYNTHETIC",

        "title": "Evidence coverage control",

        "pdf_page": 1,

        "text": text
    }


def make_answer(text):

    return {

        "status": "answered",

        "answer": text,

        "citations": ["S1"]
    }


def run_tests():

    source = [

        make_source(
            "The container identifier is BOX-902. "
            "The capacity is 40 litres."
        )
    ]

    supported = make_answer(
        "The capacity is 40 litres."
    )

    wrong_number = make_answer(
        "The capacity is 90 litres."
    )

    tests = {

        "supported_lookup_preserved":

            screen_answer(

                "What is the capacity?",

                source,

                supported

            )[0] == supported,

        "unsupported_number_blocked":

            screen_answer(

                "What is the capacity?",

                source,

                wrong_number

            )[0] == abstain(),

        "missing_field_blocked":

            screen_answer(

                "What is the manufacturing location?",

                source,

                supported

            )[0] == abstain(),

        "partial_question_blocked":

            screen_answer(

                "What is the capacity and colour?",

                source,

                supported

            )[0] == abstain(),

        "complete_multiple_fields":

            coverage_report(

                "What is the container identifier "
                "and capacity?",

                source

            )["passed"],

        "empty_evidence_blocked":

            screen_answer(

                "What is the capacity?",

                [],

                supported

            )[0] == abstain(),

        "abstention_preserved":

            screen_answer(

                "What is the capacity?",

                source,

                abstain()

            )[0] == abstain(),

        "cited_evidence_only":

            screen_answer(

                "What is the colour?",

                source + [

                    make_source(
                        "The colour is blue.",
                        "S2"
                    )
                ],

                make_answer("Blue")

            )[0] == abstain(),

        "weight_normalization":

            "weight" in tokenize(
                "The sample weighs 12 kilograms."
            ),

        "conceptual_question_not_forced":

            not coverage_report(

                "How does this process work?",

                source

            )["direct_lookup"]
    }

    print("\nCONTROLLED SOFTWARE TESTS")

    for name, passed in tests.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status} - {name}")

    require(

        all(tests.values()),

        "Controlled software tests failed"
    )

    return tests


# ==========================================================
# LOAD AND REVIEW PREVIOUS 20 RESULTS
# ==========================================================

def load_previous_results():

    summary = read_json(

        PREVIOUS_RUN /
        "answer_completeness_summary.json"
    )

    require(

        summary["model"] == MODEL,

        "Incorrect baseline model"
    )

    require(

        summary["model_digest"] == EXPECTED_DIGEST,

        "Incorrect model digest"
    )

    require(

        summary["heldout_questions_used"] == 0,

        "Held-out questions must remain unused"
    )

    rows = read_jsonl(

        PREVIOUS_RUN /
        "verification_results.jsonl"
    )

    require(

        len(rows) == 20,

        "Expected 20 previous records"
    )

    return rows


def review_previous(record):

    before = record["final_response"]

    final, audit = screen_answer(

        record["question"],

        record["context"],

        before
    )

    stage.validate_response(

        json.dumps(final),

        record["context"]
    )

    changed = final != before

    if changed:

        passed = (

            final["status"]
            == record["expected_status"]

            and record["verifier"]["error"] is None
        )

    else:

        # Preserve the original case evaluation,
        # including earlier exact-answer checks.

        passed = record["passed"]

    return {

        "case_id": record["case_id"],

        "category": record["category"],

        "question": record["question"],

        "context": record["context"],

        "previous_response": before,

        "final_response": final,

        "expected_status":
            record["expected_status"],

        "previous_passed": record["passed"],

        "final_passed": passed,

        "response_changed": changed,

        "coverage_audit": audit,

        "model_error": None,

        "fresh_case": False
    }


# ==========================================================
# FRESH PIPELINE CONTROLS
# ==========================================================

def fresh_case(

    case_id,

    question,

    evidence,

    expected_status,

    expected_values=None
):

    return {

        "case_id": case_id,

        "category": "fresh_pipeline_control",

        "question": question,

        "context": [

            make_source(evidence)

        ] if evidence else [],

        "expected_status": expected_status,

        "expected_values":
            expected_values or []
    }


def fresh_cases():

    return [

        fresh_case(

            "N001",

            "What is the calibration code?",

            "The calibration code is LIME-604.",

            "answered",

            ["LIME-604"]
        ),

        fresh_case(

            "N002",

            "What is the sample code and batch count?",

            "The sample code is BATCH-590. "
            "The batch count is 18.",

            "answered",

            ["BATCH-590", "18"]
        ),

        fresh_case(

            "N003",

            "What is the revision number?",

            "The equipment identifier is EQ-921.",

            "abstain"
        ),

        fresh_case(

            "N004",

            "What is the device serial number "
            "and service interval?",

            "The device serial number is SN-392.",

            "abstain"
        ),

        fresh_case(

            "N005",

            "What is the maximum allowed pressure?",

            "The maximum allowed pressure is 35 kPa.",

            "answered",

            ["35", "kPa"]
        ),

        fresh_case(

            "N006",

            "What is the record identifier?",

            "",

            "abstain"
        )
    ]


# ==========================================================
# FRESH END-TO-END PIPELINE
# ==========================================================

def run_fresh_case(session, case):

    question = case["question"]

    context = case["context"]

    precheck = coverage_report(

        question,

        context
    )

    error = None

    raw = ""

    latency = 0.0

    generation_called = False

    verification_called = False

    original = abstain()

    checked = abstain()

    verification = None

    if not precheck["passed"]:

        audit = {

            "action": "pre_generation_abstention",

            **precheck
        }

    else:

        try:

            generation_called = True

            generated = stage.generate(

                session,

                question,

                context
            )

            latency = generated[
                "latency_seconds"
            ]

            raw = generated[
                "raw_response"
            ]

            require(

                generated["completed"],

                "Incomplete generation"
            )

            require(

                generated.get("done_reason")
                != "length",

                "Generation was truncated"
            )

            stage.validate_response(

                raw,

                context
            )

            original = json.loads(raw)

            checked, audit = screen_answer(

                question,

                context,

                original
            )

            if checked["status"] == "answered":

                verification_called = True

                verification = verifier.verify_answer(

                    session,

                    question,

                    context,

                    checked
                )

                require(

                    verification["error"] is None,

                    "Model-assisted verification failed"
                )

                checked = verifier.apply_verdict(

                    checked,

                    verification
                )

            stage.validate_response(

                json.dumps(checked),

                context
            )

        except Exception as exc:

            error = str(exc)

            checked = abstain()

            audit = {

                "action": "execution_error",

                "reason": error
            }

    # Expected results are used only for scoring.
    # These fields are never included in model inputs.

    expected_values_present = all(

        re.search(

            r"(?<!\w)"
            + re.escape(value)
            + r"(?!\w)",

            checked["answer"],

            flags=re.IGNORECASE
        )

        for value in case["expected_values"]
    )

    passed = (

        checked["status"]
        == case["expected_status"]

        and expected_values_present

        and error is None
    )

    return {

        **case,

        "previous_response": original,

        "final_response": checked,

        "final_passed": passed,

        "coverage_audit": audit,

        "model_error": error,

        "generation_called":
            generation_called,

        "verification_called":
            verification_called,

        "generation_latency_seconds":
            latency,

        "raw_generation": raw,

        "verification": verification,

        "fresh_case": True
    }


# ==========================================================
# DASHBOARD
# ==========================================================

def create_dashboard(path, rows, summary):

    def esc(value):

        return html.escape(
            str(value)
        )

    cards = ""

    for row in rows:

        color = (

            "#22c55e"

            if row["final_passed"]

            else "#ef4444"
        )

        result = (

            "PASS"

            if row["final_passed"]

            else "FAIL"
        )

        before = esc(
            row["previous_response"]["answer"]
        )

        after = esc(
            row["final_response"]["answer"]
        )

        audit = esc(

            json.dumps(

                row["coverage_audit"],

                indent=2
            )
        )

        evidence = esc(

            json.dumps(

                row["context"],

                indent=2,

                ensure_ascii=False
            )
        )

        cards += f"""

        <section class="card">

            <h2>{esc(row["case_id"])}</h2>

            <p>{esc(row["category"])}</p>

            <h3>Question</h3>

            <p>{esc(row["question"])}</p>

            <details>

                <summary>Source evidence</summary>

                <pre>{evidence}</pre>

            </details>

            <div class="grid">

                <div>

                    <h3>Previous response</h3>

                    <p>{before}</p>

                </div>

                <div>

                    <h3>Final response</h3>

                    <p>{after}</p>

                </div>

            </div>

            <details>

                <summary>Evidence coverage audit</summary>

                <pre>{audit}</pre>

            </details>

            <strong style="color:{color}">

                {result}

            </strong>

        </section>

        """

    report = esc(

        json.dumps(summary, indent=2)
    )

    page = f"""

    <!DOCTYPE html>

    <html>

    <head>

        <meta charset="utf-8">

        <title>DocuMind AI | Final LLM Validation</title>

        <style>

            body {{

                background: #0b1220;

                color: #e2e8f0;

                font-family: Arial, sans-serif;

                padding: 30px;
            }}

            h1, h2, h3 {{

                color: #38bdf8;
            }}

            .card {{

                background: #1e293b;

                border: 1px solid #334155;

                border-radius: 12px;

                padding: 25px;

                margin: 18px 0;
            }}

            .grid {{

                display: grid;

                grid-template-columns:
                    repeat(auto-fit, minmax(260px, 1fr));

                gap: 24px;
            }}

            pre {{

                white-space: pre-wrap;

                overflow-wrap: anywhere;

                background: #111827;

                padding: 15px;

                border-radius: 8px;
            }}

        </style>

    </head>

    <body>

        <h1>DOCUMIND AI | Final LLM Validation</h1>

        <p>

            Conservative literal evidence coverage,
            model-assisted verification and development
            regression controls.

            Not independent semantic accuracy.

        </p>

        <div class="grid">

            <div class="card">

                <h3>Previous regression cases</h3>

                <h1>
                    {summary["previous_cases_passed"]}/20
                </h1>

            </div>

            <div class="card">

                <h3>Fresh pipeline controls</h3>

                <h1>
                    {summary["fresh_cases_passed"]}/6
                </h1>

            </div>

            <div class="card">

                <h3>Total diagnostic cases passed</h3>

                <h1>
                    {summary["total_passed"]}/26
                </h1>

            </div>

        </div>

        <h2>{esc(summary["status"])}</h2>

        {cards}

        <h2>Final execution summary</h2>

        <pre>{report}</pre>

    </body>

    </html>

    """

    path.write_text(

        page,

        encoding="utf-8"
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    started = time.perf_counter()

    print("=" * 60)

    print("DOCUMIND AI")

    print("STEP 19E - FINAL LLM VALIDATION")

    print("=" * 60)

    tests = run_tests()

    stage.MODEL = MODEL

    stage.load_development()

    original_file = (

        PREVIOUS_RUN /
        "verification_results.jsonl"
    )

    original_hash = sha256(
        original_file
    )

    previous = load_previous_results()

    session = stage.create_session()

    info = stage.get_model_info(
        session
    )

    require(

        info["digest"] == EXPECTED_DIGEST,

        "Unexpected Ollama model digest"
    )

    results = []

    print("\nReviewing previous regression cases...")

    for row in previous:

        result = review_previous(
            row
        )

        results.append(result)

        print(

            result["case_id"],

            "|",

            result["coverage_audit"]["action"],

            "| Passed:",

            result["final_passed"]
        )

    print("\nExecuting fresh pipeline controls...")

    for case in fresh_cases():

        result = run_fresh_case(

            session,

            case
        )

        results.append(result)

        print(

            result["case_id"],

            "|",

            result["final_response"]["status"],

            "| Passed:",

            result["final_passed"]
        )

    final_model = stage.get_model_info(
        session
    )

    session.close()

    stage.load_development()

    previous_passed = sum(

        row["final_passed"]

        for row in results

        if not row["fresh_case"]
    )

    fresh_passed = sum(

        row["final_passed"]

        for row in results

        if row["fresh_case"]
    )

    total_passed = (

        previous_passed + fresh_passed
    )

    errors = sum(

        row["model_error"] is not None

        for row in results
    )

    preserved = (

        sha256(original_file)

        == original_hash
    )

    model_unchanged = (

        final_model["digest"]

        == EXPECTED_DIGEST
    )

    stage_passed = all([

        previous_passed == 20,

        fresh_passed == 6,

        errors == 0,

        preserved,

        model_unchanged
    ])

    run_id = datetime.now().strftime(

        "run_%Y%m%d_%H%M%S_%f"
    )

    output = OUTPUT / run_id

    output.mkdir(

        parents=True,

        exist_ok=False
    )

    summary = {

        "project": "DocuMind AI",

        "step": 19,

        "substep": "19E",

        "selected_model":

            MODEL if stage_passed else None,

        "model_digest": EXPECTED_DIGEST,

        "model_selection_provisional": True,

        "previous_cases": 20,

        "previous_cases_passed":
            previous_passed,

        "fresh_pipeline_cases": 6,

        "fresh_cases_passed": fresh_passed,

        "total_cases": len(results),

        "total_passed": total_passed,

        "total_failed":
            len(results) - total_passed,

        "diagnostic_pass_pct": round(

            100 * total_passed / len(results),

            2
        ),

        "previous_failures_corrected": sum(

            not row["previous_passed"]

            and row["final_passed"]

            for row in results

            if not row["fresh_case"]
        ),

        "fresh_generation_calls": sum(

            row.get("generation_called", False)

            for row in results
        ),

        "fresh_verification_calls": sum(

            row.get("verification_called", False)

            for row in results
        ),

        "execution_errors": errors,

        "previous_results_preserved":
            preserved,

        "model_digest_unchanged":
            model_unchanged,

        "frozen_dataset_reverified": True,

        "heldout_questions_used": 0,

        "literal_evidence_guard_enabled": True,

        "model_assisted_verification_enabled":
            True,

        "independent_semantic_accuracy_evaluated":
            False,

        "retrieval_accuracy_evaluated": False,

        "production_readiness_verified": False,

        "controlled_tests": tests,

        "stage_passed": stage_passed,

        "status":

            "DEVELOPMENT_LLM_INTEGRATION_PASSED"

            if stage_passed

            else "REVIEW_REQUIRED",

        "scope":

            "Development regression and fresh synthetic "
            "pipeline controls. Literal coverage is "
            "conservative and may reject paraphrases. "
            "Not a proof of semantic accuracy.",

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    save_json(

        output / "final_llm_summary.json",

        summary
    )

    with (

        output / "final_llm_results.jsonl"

    ).open(

        "w",

        encoding="utf-8"

    ) as file:

        for row in results:

            file.write(

                json.dumps(

                    row,

                    ensure_ascii=False

                ) + "\n"
            )

    with (

        output / "final_llm_metrics.csv"

    ).open(

        "w",

        newline="",

        encoding="utf-8-sig"

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "case_id",

            "category",

            "final_status",

            "expected_status",

            "guard_action",

            "passed"
        ])

        for row in results:

            writer.writerow([

                row["case_id"],

                row["category"],

                row["final_response"]["status"],

                row["expected_status"],

                row["coverage_audit"]["action"],

                row["final_passed"]
            ])

    create_dashboard(

        output / "final_llm_dashboard.html",

        results,

        summary
    )

    print("\n" + "=" * 60)

    print("STEP 19E FINAL SUMMARY")

    print("=" * 60)

    print(

        json.dumps(

            summary,

            indent=2
        )
    )

    print("\nOutputs saved:", output)

    if stage_passed:

        print(

            "STEP 19 DEVELOPMENT VALIDATION COMPLETE"
        )

    else:

        print(

            "STEP 19 REVIEW REQUIRED"
        )


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--self-test",

        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            run_tests()

            load_previous_results()

            print("\nPREVIOUS RESULTS VERIFIED")

            print("ALL CONTROLLED TESTS PASSED")

        else:

            main()

    except Exception as exc:

        print(

            "\nSTEP 19E STOPPED:",

            exc,

            file=sys.stderr
        )

        sys.exit(1)