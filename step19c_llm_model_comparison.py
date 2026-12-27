import argparse
import csv
import hashlib
import html
import json
import sys
from pathlib import Path
from datetime import datetime

import step19_llm_integration as stage19
import step19b_response_guard as guard


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

INTEGRATION_DIR = ROOT / "outputs" / "llm_integration"

BASELINE_RUN = (
    INTEGRATION_DIR /
    "run_20261225_163741_627885"
)

OUTPUT_DIR = ROOT / "outputs" / "llm_model_comparison"

BASELINE_MODEL = "qwen2.5:1.5b"
CANDIDATE_MODEL = "qwen2.5:3b"

SUMMARY_FILE = "llm_integration_summary.json"
RESPONSE_FILE = "llm_responses.jsonl"
PROMPT_FILE = "prompt_configuration.json"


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


def fingerprint(value):
    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


# ==========================================================
# MATCHED CASE VERIFICATION
# ==========================================================

def case_fingerprints(rows):

    signatures = []

    for row in rows:

        case = row.get("case", row)

        require(
            isinstance(case, dict),
            "Invalid case record"
        )

        require(
            "question" in case,
            "Question missing from response record"
        )

        require(
            "context" in case,
            "Context missing from response record"
        )

        signature = fingerprint({
            "question": case["question"],
            "context": case["context"]
        })

        signatures.append(signature)

    return sorted(signatures)


def comparable_prompt(config):

    excluded = {
        "model",
        "model_id",
        "model_digest",
        "model_name"
    }

    return {
        key: value
        for key, value in config.items()
        if key not in excluded
    }


# ==========================================================
# BASELINE VALIDATION
# ==========================================================

def load_baseline():

    required_files = [
        SUMMARY_FILE,
        RESPONSE_FILE,
        PROMPT_FILE
    ]

    for filename in required_files:

        require(
            (BASELINE_RUN / filename).is_file(),
            f"Missing baseline file: {filename}"
        )

    summary = read_json(
        BASELINE_RUN / SUMMARY_FILE
    )

    responses = read_jsonl(
        BASELINE_RUN / RESPONSE_FILE
    )

    require(
        summary["model"] == BASELINE_MODEL,
        "Incorrect baseline model"
    )

    require(
        summary["substep"] == "19B",
        "Baseline must be Step 19B"
    )

    require(
        summary["total_generation_attempts"] == 14,
        "Unexpected baseline case count"
    )

    require(
        len(responses) == 14,
        "Incomplete baseline responses"
    )

    require(
        summary["heldout_questions_used"] == 0,
        "Held-out data leakage detected"
    )

    require(
        summary["frozen_dataset_unchanged"],
        "Frozen dataset verification failed"
    )

    return summary, responses


# ==========================================================
# CONTROLLED TESTS
# ==========================================================

def run_tests():

    example = [{
        "question": "What is the reference code?",
        "context": [
            {"text": "Reference code is TEST-123."}
        ]
    }]

    modified = [{
        "question": "What is the reference code?",
        "context": [
            {"text": "Reference code is TEST-999."}
        ]
    }]

    prompt_a = {
        "model": "model-a",
        "system_prompt": "Use evidence only."
    }

    prompt_b = {
        "model": "model-b",
        "system_prompt": "Use evidence only."
    }

    prompt_c = {
        "model": "model-b",
        "system_prompt": "Use general knowledge."
    }

    tests = {

        "identical_cases_match":
            case_fingerprints(example)
            == case_fingerprints(example),

        "changed_evidence_detected":
            case_fingerprints(example)
            != case_fingerprints(modified),

        "model_difference_allowed":
            comparable_prompt(prompt_a)
            == comparable_prompt(prompt_b),

        "prompt_change_detected":
            comparable_prompt(prompt_a)
            != comparable_prompt(prompt_c),

        "different_models":
            BASELINE_MODEL != CANDIDATE_MODEL,

        "existing_guard_available":
            callable(guard.main)
    }

    print("\nCONTROLLED TESTS")

    for name, passed in tests.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status} - {name}")

    require(
        all(tests.values()),
        "Controlled tests failed"
    )

    return tests


# ==========================================================
# EXECUTE CANDIDATE MODEL
# ==========================================================

def run_candidate():

    before = {
        path.resolve()
        for path in INTEGRATION_DIR.glob("run_*")
        if path.is_dir()
    }

    original_model = stage19.MODEL

    original_guard_model = getattr(
        guard,
        "MODEL",
        None
    )

    print("\nRunning candidate model...")
    print("Model:", CANDIDATE_MODEL)
    print("Reusing Step 19B validation rules.")
    print("Previous outputs remain unchanged.")

    stage19.MODEL = CANDIDATE_MODEL

    if original_guard_model is not None:
        guard.MODEL = CANDIDATE_MODEL

    try:

        guard.main()

    finally:

        stage19.MODEL = original_model

        if original_guard_model is not None:
            guard.MODEL = original_guard_model

    after = {
        path.resolve()
        for path in INTEGRATION_DIR.glob("run_*")
        if path.is_dir()
    }

    candidates = [
        path
        for path in after - before
        if (path / SUMMARY_FILE).is_file()
        and (path / RESPONSE_FILE).is_file()
        and (path / PROMPT_FILE).is_file()
    ]

    require(
        len(candidates) == 1,
        "Could not identify a unique candidate run"
    )

    candidate_run = candidates[0]

    summary = read_json(
        candidate_run / SUMMARY_FILE
    )

    require(
        summary["model"] == CANDIDATE_MODEL,
        "Candidate model was not applied"
    )

    return candidate_run, summary


# ==========================================================
# COMPARISON METRICS
# ==========================================================

def metrics(summary):

    attempts = summary["total_generation_attempts"]

    valid = summary["valid_responses"]

    development = summary["development_cases"]

    development_matches = (
        summary["development_status_matches"]
    )

    controls = summary["synthetic_controls"]

    controls_passed = (
        summary["synthetic_controls_passed"]
    )

    return {

        "model": summary["model"],

        "generation_attempts": attempts,

        "raw_valid_responses":
            summary["raw_valid_responses"],

        "final_valid_responses": valid,

        "valid_response_pct":
            round(100 * valid / attempts, 2),

        "guard_normalizations":
            summary["guard_normalizations"],

        "development_status_matches":
            development_matches,

        "development_cases":
            development,

        "development_status_match_pct":
            round(
                100 * development_matches / development,
                2
            ),

        "synthetic_controls_passed":
            controls_passed,

        "synthetic_controls":
            controls,

        "synthetic_control_pass_pct":
            round(
                100 * controls_passed / controls,
                2
            ),

        "median_latency_seconds":
            summary["median_latency_seconds"],

        "stage_passed":
            summary["stage_passed"]
    }


# ==========================================================
# HTML DASHBOARD
# ==========================================================

def create_dashboard(
    output,
    rows,
    summary,
    candidate_run
):

    def esc(value):
        return html.escape(str(value))

    cards = ""

    for row in rows:

        passed = row["stage_passed"]

        color = "#22c55e" if passed else "#f59e0b"

        status = (
            "PASSED"
            if passed
            else "REVIEW REQUIRED"
        )

        cards += f"""
        <section class="card">

            <h2>{esc(row["model"])}</h2>

            <p>Valid responses</p>
            <h1>
                {row["final_valid_responses"]}
                / {row["generation_attempts"]}
            </h1>

            <p>Development status matches</p>
            <h1>
                {row["development_status_matches"]}
                / {row["development_cases"]}
            </h1>

            <p>Synthetic controls</p>
            <h1>
                {row["synthetic_controls_passed"]}
                / {row["synthetic_controls"]}
            </h1>

            <p>Median response latency</p>
            <h2>{row["median_latency_seconds"]} s</h2>

            <strong style="color:{color}">
                {status}
            </strong>

        </section>
        """

    headers = list(rows[0].keys())

    table_head = "".join(
        f"<th>{esc(key.replace('_', ' '))}</th>"
        for key in headers
    )

    table_body = ""

    for row in rows:

        cells = "".join(
            f"<td>{esc(row[key])}</td>"
            for key in headers
        )

        table_body += f"<tr>{cells}</tr>"

    baseline_link = (
        BASELINE_RUN / "llm_dashboard.html"
    ).as_uri()

    candidate_link = (
        candidate_run / "llm_dashboard.html"
    ).as_uri()

    summary_text = esc(
        json.dumps(summary, indent=2)
    )

    dashboard = f"""
    <!DOCTYPE html>
    <html lang="en">

    <head>

        <meta charset="utf-8">

        <title>DocuMind AI | LLM Comparison</title>

        <style>

            * {{
                box-sizing: border-box;
            }}

            body {{
                background: #0b1220;
                color: #e2e8f0;
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 32px;
            }}

            h1, h2 {{
                color: #38bdf8;
            }}

            .grid {{
                display: grid;
                grid-template-columns:
                    repeat(auto-fit, minmax(280px, 1fr));
                gap: 20px;
            }}

            .card {{
                background: #1e293b;
                padding: 24px;
                border-radius: 12px;
                border: 1px solid #334155;
            }}

            .table-box {{
                overflow-x: auto;
                margin: 24px 0;
            }}

            table {{
                width: 100%;
                border-collapse: collapse;
            }}

            th, td {{
                padding: 13px;
                text-align: left;
                border: 1px solid #334155;
            }}

            th {{
                background: #164e63;
            }}

            pre {{
                white-space: pre-wrap;
                overflow-wrap: anywhere;
                background: #1e293b;
                padding: 20px;
                border-radius: 10px;
            }}

            a {{
                color: #38bdf8;
                display: inline-block;
                margin: 15px 24px 15px 0;
            }}

        </style>

    </head>

    <body>

        <h1>DOCUMIND AI | LLM Model Comparison</h1>

        <p>
            Matched development questions and synthetic
            controls. Not held-out semantic accuracy.
        </p>

        <div class="grid">

            {cards}

        </div>

        <h2>Model Comparison Metrics</h2>

        <div class="table-box">

            <table>

                <thead>
                    <tr>{table_head}</tr>
                </thead>

                <tbody>
                    {table_body}
                </tbody>

            </table>

        </div>

        <h2>Detailed Model Responses</h2>

        <a href="{esc(baseline_link)}">
            Open Qwen 1.5B dashboard
        </a>

        <a href="{esc(candidate_link)}">
            Open Qwen 3B dashboard
        </a>

        <h2>Experiment Summary</h2>

        <pre>{summary_text}</pre>

    </body>

    </html>
    """

    output.write_text(
        dashboard,
        encoding="utf-8"
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 19C - LLM MODEL COMPARISON")
    print("=" * 60)

    tests = run_tests()

    print("\nValidating Step 19B...")

    baseline, baseline_rows = load_baseline()

    baseline_hashes = {
        filename: sha256(BASELINE_RUN / filename)
        for filename in [
            SUMMARY_FILE,
            RESPONSE_FILE,
            PROMPT_FILE
        ]
    }

    print("Baseline verified:", BASELINE_MODEL)

    candidate_run, candidate = run_candidate()

    candidate_rows = read_jsonl(
        candidate_run / RESPONSE_FILE
    )

    require(
        len(candidate_rows) == 14,
        "Incomplete candidate responses"
    )

    same_cases = (
        case_fingerprints(baseline_rows)
        == case_fingerprints(candidate_rows)
    )

    baseline_prompt = read_json(
        BASELINE_RUN / PROMPT_FILE
    )

    candidate_prompt = read_json(
        candidate_run / PROMPT_FILE
    )

    same_prompt = (
        comparable_prompt(baseline_prompt)
        == comparable_prompt(candidate_prompt)
    )

    baseline_preserved = all(
        sha256(BASELINE_RUN / filename) == digest
        for filename, digest
        in baseline_hashes.items()
    )

    heldout_unused = (
        baseline["heldout_questions_used"] == 0
        and candidate["heldout_questions_used"] == 0
    )

    dataset_preserved = (
        baseline["frozen_dataset_unchanged"]
        and candidate["frozen_dataset_unchanged"]
    )

    comparison_valid = all([
        same_cases,
        same_prompt,
        baseline_preserved,
        heldout_unused,
        dataset_preserved,
        candidate["model_digest_unchanged"]
    ])

    rows = [
        metrics(baseline),
        metrics(candidate)
    ]

    selected_model = None

    if comparison_valid:

        if candidate["stage_passed"]:
            selected_model = CANDIDATE_MODEL

        elif baseline["stage_passed"]:
            selected_model = BASELINE_MODEL

    stage_passed = (
        comparison_valid
        and selected_model is not None
    )

    run_id = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    output = OUTPUT_DIR / run_id

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    summary = {

        "project": "DocuMind AI",

        "step": 19,

        "substep": "19C",

        "baseline_model": BASELINE_MODEL,

        "candidate_model": CANDIDATE_MODEL,

        "baseline_model_digest":
            baseline["model_digest"],

        "candidate_model_digest":
            candidate["model_digest"],

        "baseline_run":
            str(BASELINE_RUN),

        "candidate_run":
            str(candidate_run),

        "matched_cases_verified":
            same_cases,

        "matched_prompt_configuration":
            same_prompt,

        "baseline_outputs_preserved":
            baseline_preserved,

        "frozen_dataset_unchanged":
            dataset_preserved,

        "heldout_questions_used":
            candidate["heldout_questions_used"],

        "no_heldout_leakage":
            heldout_unused,

        "comparison_valid":
            comparison_valid,

        "model_metrics":
            rows,

        "selected_model":
            selected_model,

        "selection_is_provisional":
            True,

        "controlled_tests":
            tests,

        "semantic_answer_accuracy_evaluated":
            False,

        "citation_entailment_evaluated":
            False,

        "retrieval_accuracy_evaluated":
            False,

        "stage_passed":
            stage_passed,

        "status":
            "LLM_INTEGRATION_PASSED"
            if stage_passed
            else "REVIEW_REQUIRED",

        "scope":
            "Matched development-only LLM diagnostics. "
            "Not held-out retrieval or semantic accuracy."
    }

    save_json(
        output / "llm_model_comparison_summary.json",
        summary
    )

    with (
        output / "llm_model_metrics.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    create_dashboard(
        output / "llm_model_comparison_dashboard.html",
        rows,
        summary,
        candidate_run
    )

    print("\n" + "=" * 60)
    print("STEP 19C COMPARISON SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nOutputs saved:", output)

    if stage_passed:
        print("STEP 19 INTEGRATION PASSED")
    else:
        print("STEP 19 REVIEW REQUIRED")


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

            load_baseline()

            print("\nBASELINE ARTIFACTS FOUND")
            print("ALL CONTROLLED TESTS PASSED")

        else:

            main()

    except Exception as exc:

        print(
            "\nSTEP 19C STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)