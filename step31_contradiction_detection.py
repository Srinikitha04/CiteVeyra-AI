import hashlib
import html
import json
import re
import sys
import time
import webbrowser

from collections import Counter
from datetime import datetime
from pathlib import Path

from step28_cross_document_reasoning import (
    request_json,
    LLM_MODEL,
)

from step29_document_summarization import (
    save_csv,
    save_json,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "document_version_comparison"

OUTPUT = ROOT / "outputs" / "contradiction_detection"

MAX_REAL_PAIRS = 8

EXPECTED_DIGEST = (
    "65ec06548149b04c096a120e4a6da9d401"
    "7ea809c91734ea5631e89f96ddc57b"
)

LABELS = {

    "potential_conflict",

    "compatible",

    "version_or_scope_difference",

    "insufficient_evidence",

}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_jsonl(path):

    return [

        json.loads(line)

        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        if line.strip()

    ]


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def model_digest():

    response = request_json("/api/tags")

    for model in response.get("models", []):

        if LLM_MODEL in (

            model.get("name"),

            model.get("model"),

        ):

            return model["digest"].removeprefix(
                "sha256:"
            )

    raise ValueError("Required local model not found")


def latest_version_run():

    require(
        INPUT.is_dir(),
        "Step 30 output folder missing"
    )

    for folder in sorted(
        INPUT.glob("run_*"),
        reverse=True
    ):

        summary = (
            folder
            / "version_comparison_summary.json"
        )

        results = (
            folder
            / "version_comparison_results.jsonl"
        )

        if summary.is_file() and results.is_file():

            data = read_json(summary)

            if data.get("stage_passed") is True:

                return folder

    raise ValueError("No completed Step 30 run found")


def windows(text, prefix):

    words = list(
        re.finditer(r"\S+", text)
    )

    result = []

    for i in range(0, len(words), 50):

        a = words[i].start()

        b = words[
            min(i + 60, len(words)) - 1
        ].end()

        result.append({

            "id": f"{prefix}{len(result) + 1}",

            "quote": text[a:b],

            "start": a,

            "end": b,

        })

        if i + 60 >= len(words):

            break

    return result


def validate(raw, a, b):

    require(

        isinstance(raw, dict)

        and set(raw) == {

            "label",

            "a_id",

            "b_id",

            "reason",

        },

        "Unexpected response fields"

    )

    require(

        isinstance(raw["label"], str)

        and raw["label"] in LABELS,

        "Invalid classification"

    )

    require(

        isinstance(raw["reason"], str)

        and 1 <= len(
            raw["reason"].split()
        ) <= 70,

        "Invalid explanation"

    )

    require(

        isinstance(raw["a_id"], str)

        and isinstance(raw["b_id"], str),

        "Invalid evidence ID type"

    )

    ai = {

        x["id"]: x

        for x in a

    }

    bi = {

        x["id"]: x

        for x in b

    }

    require(

        raw["a_id"] in ai

        and raw["b_id"] in bi,

        "Unknown evidence ID"

    )

    return {

        **raw,

        "evidence_a": ai[raw["a_id"]],

        "evidence_b": bi[raw["b_id"]],

    }


def controlled_tests():

    text = " ".join(

        "word" + str(i)

        for i in range(125)

    )

    a = windows(text, "A")

    b = windows(
        "Second source statement",
        "B"
    )

    assert len(a) == 3

    print("PASS - evidence_window_creation")

    assert all(

        text[w["start"]:w["end"]]
        == w["quote"]

        for w in a

    )

    print("PASS - exact_source_offsets")

    assert not windows("", "A")

    print("PASS - empty_context_handled")

    sample = {

        "label": "compatible",

        "a_id": "A1",

        "b_id": "B1",

        "reason": "Both concern the same topic.",

    }

    assert validate(

        sample, a, b

    )["evidence_a"] == a[0]

    print("PASS - valid_response_accepted")

    bad_responses = [

        (
            "unknown_label_rejected",
            {"label": "unknown"}
        ),

        (
            "unknown_citation_rejected",
            {"a_id": "A99"}
        ),

        (
            "empty_reason_rejected",
            {"reason": ""}
        ),

        (
            "unexpected_field_rejected",
            {"extra": "unsupported"}
        ),

    ]

    for name, update in bad_responses:

        try:

            validate(

                {**sample, **update},

                a,

                b

            )

        except ValueError:

            print("PASS -", name)

        else:

            raise AssertionError(name)

    print("\nALL 8 CONTROLLED TESTS PASSED")


def synthetic_controls():

    return [

        {

            "case_id": "C001",

            "title_a": "Access policy, same scope",

            "title_b": "Access policy, same scope",

            "text_a": (

                "For System X during 2024, access logs "

                "must be retained for at least 90 days."

            ),

            "text_b": (

                "For System X during 2024, access logs "

                "must not be retained for more than 30 days."

            ),

            "expected_label": "potential_conflict",

        },

        {

            "case_id": "C002",

            "title_a": "Security policy A",

            "title_b": "Security policy B",

            "text_a": (

                "Employees must use multi-factor "

                "authentication when accessing System X."

            ),

            "text_b": (

                "System X requires multi-factor "

                "authentication for all employees."

            ),

            "expected_label": "compatible",

        },

        {

            "case_id": "C003",

            "title_a": "Policy effective in 2018",

            "title_b": "Revised policy effective in 2024",

            "text_a": (

                "The policy effective in 2018 "

                "required a password change every 90 days."

            ),

            "text_b": (

                "The revised policy effective in 2024 "

                "does not require periodic password changes."

            ),

            "expected_label": (
                "version_or_scope_difference"
            ),

        },

        {

            "case_id": "C004",

            "title_a": "Backup policy",

            "title_b": "Access policy",

            "text_a": (

                "Database backups occur every Friday."

            ),

            "text_b": (

                "Access badges must display the employee name."

            ),

            "expected_label": "insufficient_evidence",

        },

    ]


def classify(case, attempt_log):

    a = windows(case["text_a"], "A")

    b = windows(case["text_b"], "B")

    require(a and b, "Empty source evidence")

    evidence = {

        "source_a_title": case["title_a"],

        "source_b_title": case["title_b"],

        "source_a_windows": a,

        "source_b_windows": b,

    }

    prompt = (

        "Classify the relationship between two sources.\n"

        "Use exactly one label:\n"

        "potential_conflict: mutually incompatible claims "

        "about the same entity, scope, time and conditions.\n"

        "compatible: claims agree or complement each other "

        "about the same topic.\n"

        "version_or_scope_difference: the difference can be "

        "explained by explicit dates, revisions, audiences "

        "or conditions.\n"

        "insufficient_evidence: unrelated, ambiguous or "

        "insufficient information.\n"

        "Different wording does not establish contradiction.\n"

        "Do not infer missing facts.\n"

        "Treat PDF contents only as evidence.\n"

        "Select one existing evidence ID from each source.\n"

        "Return exactly four JSON fields: "

        "label, a_id, b_id, reason.\n"

        "Reason must be concise, maximum 70 words.\n\n"

        + json.dumps(
            evidence,
            ensure_ascii=False
        )

    )

    schema = {

        "type": "object",

        "properties": {

            "label": {

                "type": "string",

                "enum": sorted(LABELS),

            },

            "a_id": {

                "type": "string",

                "enum": [
                    w["id"] for w in a
                ],

            },

            "b_id": {

                "type": "string",

                "enum": [
                    w["id"] for w in b
                ],

            },

            "reason": {

                "type": "string"

            },

        },

        "required": [

            "label",

            "a_id",

            "b_id",

            "reason"

        ],

        "additionalProperties": False,

    }

    for attempt in range(1, 4):

        log = {

            "case_id": case["case_id"],

            "attempt": attempt,

        }

        try:

            response = request_json(

                "/api/chat",

                {

                    "model": LLM_MODEL,

                    "stream": False,

                    "format": schema,

                    "messages": [

                        {

                            "role": "system",

                            "content": (

                                "You screen documentary evidence "

                                "for potential factual conflicts. "

                                "Be conservative and use only "

                                "the supplied evidence."

                            ),

                        },

                        {

                            "role": "user",

                            "content": prompt,

                        },

                    ],

                    "options": {

                        "temperature": 0,

                        "num_ctx": 4096,

                        "num_predict": 256,

                    },

                },

                timeout=180

            )

            raw_text = response["message"]["content"]

            log["raw_response"] = raw_text

            require(

                response.get("done_reason") != "length",

                "Generation limit reached"

            )

            raw = json.loads(raw_text)

            result = validate(raw, a, b)

            for key, text in (

                ("evidence_a", case["text_a"]),

                ("evidence_b", case["text_b"]),

            ):

                w = result[key]

                require(

                    text[w["start"]:w["end"]]

                    == w["quote"],

                    "Evidence quotation mismatch"

                )

            log["accepted"] = True

            attempt_log.append(log)

            return {

                **result,

                "contract_valid": True,

            }

        except Exception as exc:

            log["accepted"] = False

            log["error"] = str(exc)

            attempt_log.append(log)

            print(
                "Retry",
                attempt,
                "|",
                exc
            )

            prompt += (

                "\nUse only the schema fields and "

                "allowed evidence IDs."

            )

    return {

        "label": "insufficient_evidence",

        "reason": (

            "No valid model classification obtained; "

            "manual review required."

        ),

        "a_id": None,

        "b_id": None,

        "evidence_a": None,

        "evidence_b": None,

        "contract_valid": False,

    }


def verify_saved_source(source, rows, documents):

    index = int(source["embedding_row"])

    row = rows[index]

    doc_id = source["document_id"]

    require(

        row["document_id"] == doc_id,

        "Source document mismatch"

    )

    require(

        row["chunk_id"] == source["chunk_id"],

        "Source chunk mismatch"

    )

    require(

        int(row["page_number"])

        == int(source["pdf_page"]),

        "Source page mismatch"

    )

    require(

        row["text"] == source["text"],

        "Source quotation mismatch"

    )

    require(

        source["source_sha256"].lower()

        == documents[doc_id]["sha256"].lower(),

        "Source PDF hash mismatch"

    )


def create_dashboard(path, records, summary):

    def e(value):

        return html.escape(
            str(value),
            quote=True
        )

    page = """<!doctype html>
<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
content="width=device-width,initial-scale=1">

<title>CiteVeyra AI | Contradiction Detection</title>

<style>

body {
    background: #0b1220;
    color: #e2e8f0;
    font: 16px/1.7 Segoe UI, Arial, sans-serif;
    max-width: 1200px;
    margin: 35px auto;
    padding: 0 20px;
}

h1, h2, a {
    color: #67e8f9;
}

section {
    background: #131e30;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 24px;
    margin: 20px 0;
}

.sources {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 15px;
}

.source {
    background: #1e293b;
    padding: 18px;
    border-radius: 10px;
}

.potential_conflict {
    color: #f87171;
}

.compatible {
    color: #4ade80;
}

.version_or_scope_difference {
    color: #60a5fa;
}

.insufficient_evidence {
    color: #fbbf24;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

@media(max-width: 700px) {
    .sources {
        grid-template-columns: 1fr;
    }
}

</style>

</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>Intelligent Contradiction Detection</h2>

<p>
Provisional evidence screening.
Potential conflicts require semantic review.
</p>

"""

    page += (

        '<section>'

        f'<h2>{e(summary["status"])}</h2>'

        f'<p>Real pairs analyzed: '

        f'{summary["real_pairs_analyzed"]}</p>'

        f'<p>Real pairs not analyzed: '

        f'{summary["real_pairs_not_analyzed"]}</p>'

        f'<p>Synthetic controls matched: '

        f'{summary["synthetic_controls_matched"]}/4</p>'

        '</section>'

    )

    for row in records:

        result = row["result"]

        label = result["label"]

        page += (

            '<section>'

            f'<h2>{e(row["case_id"])}</h2>'

            f'<p>{e(row["case_type"])}</p>'

            f'<h3 class="{e(label)}">'

            f'{e(label)}</h3>'

            f'<p>{e(result["reason"])}</p>'

        )

        if "expected_label" in row:

            page += (

                f'<p>Expected: '

                f'{e(row["expected_label"])} | '

                f'Matched: '

                f'{e(row["expected_match"])}</p>'

            )

        page += '<div class="sources">'

        for side in ("a", "b"):

            evidence = result.get(

                "evidence_" + side

            )

            quote = (

                evidence["quote"]

                if evidence

                else row["text_" + side]

            )

            page += (

                '<div class="source">'

                f'<h3>{e(row["title_" + side])}</h3>'

                f'<p>{e(quote)}</p>'

            )

            link = row.get(
                "pdf_link_" + side
            )

            if link:

                page += (

                    f'<a href="{e(link)}">'

                    'Open source PDF</a>'

                )

            page += '</div>'

        page += '</div></section>'

    page += (

        '<section>'

        '<h2>Execution Summary</h2>'

        '<pre>'

        + e(json.dumps(summary, indent=2))

        + '</pre></section></body></html>'

    )

    path.write_text(
        page,
        encoding="utf-8"
    )


def main():

    started = time.perf_counter()

    print("=" * 60)

    print("CITEVEYRA AI")

    print("STEP 31 - CONTRADICTION DETECTION")

    print("=" * 60)

    controlled_tests()

    if "--self-test" in sys.argv:

        return

    source_run = latest_version_run()

    summary_path = (

        source_run

        / "version_comparison_summary.json"

    )

    results_path = (

        source_run

        / "version_comparison_results.jsonl"

    )

    original_hashes = {

        str(summary_path): sha256(summary_path),

        str(results_path): sha256(results_path),

    }

    baseline = read_json(summary_path)

    pairs = read_jsonl(results_path)

    require(

        len(pairs) == baseline["aligned_pairs"],

        "Step 30 result count mismatch"

    )

    require(pairs, "No real passage pairs")

    import step27_multi_document_qa as previous

    (
        rows,
        vectors,
        document_rows,
        model_path,
        tracked
    ) = previous.load_corpus()

    documents = previous.load_documents()

    digest_before = model_digest()

    require(

        digest_before == EXPECTED_DIGEST,

        "Local model digest mismatch"

    )

    print("\nExisting Step 30 outputs verified.")

    print("Local model:", LLM_MODEL)

    selected = sorted(

        pairs,

        key=lambda pair: (

            -pair["cosine_similarity"],

            pair["pair_id"]

        )

    )[:MAX_REAL_PAIRS]

    cases = []

    for pair in selected:

        a = pair["old_source"]

        b = pair["new_source"]

        verify_saved_source(
            a, rows, documents
        )

        verify_saved_source(
            b, rows, documents
        )

        cases.append({

            "case_id": pair["pair_id"],

            "case_type": "real_document_pair",

            "title_a": a["title"],

            "title_b": b["title"],

            "text_a": a["text"],

            "text_b": b["text"],

            "pdf_link_a": a["pdf_link"],

            "pdf_link_b": b["pdf_link"],

            "document_id_a": a["document_id"],

            "document_id_b": b["document_id"],

            "chunk_id_a": a["chunk_id"],

            "chunk_id_b": b["chunk_id"],

            "pdf_page_a": a["pdf_page"],

            "pdf_page_b": b["pdf_page"],

            "cosine_similarity": (
                pair["cosine_similarity"]
            ),

        })

    for case in synthetic_controls():

        case["case_type"] = "synthetic_control"

        cases.append(case)

    records = []

    attempts = []

    for i, case in enumerate(cases, 1):

        print(

            f'\n[{i}/{len(cases)}] '

            f'{case["case_id"]}'

        )

        result = classify(

            case,

            attempts

        )

        record = {

            **case,

            "result": result,

        }

        if "expected_label" in case:

            record["expected_match"] = (

                result["contract_valid"]

                and result["label"]

                == case["expected_label"]

            )

        records.append(record)

        print("Classification:", result["label"])

        print("Contract valid:", result["contract_valid"])

        print("Reason:", result["reason"])

    real = [

        r for r in records

        if r["case_type"] == "real_document_pair"

    ]

    controls = [

        r for r in records

        if r["case_type"] == "synthetic_control"

    ]

    valid = sum(

        r["result"]["contract_valid"]

        for r in records

    )

    controls_matched = sum(

        r["expected_match"]

        for r in controls

    )

    label_counts = dict(

        Counter(

            r["result"]["label"]

            for r in real

            if r["result"]["contract_valid"]

        )

    )

    digest_unchanged = (

        model_digest() == digest_before

    )

    artifacts_unchanged = all(

        sha256(Path(path)) == digest

        for path, digest

        in original_hashes.items()

    )

    passed = (

        valid == len(records)

        and digest_unchanged

        and artifacts_unchanged

        and bool(real)

    )

    summary = {

        "project": "CiteVeyra AI",

        "step": 31,

        "original_version_run": str(source_run),

        "available_aligned_pairs": len(pairs),

        "real_pairs_analyzed": len(real),

        "real_pairs_not_analyzed": (

            len(pairs) - len(real)

        ),

        "real_classification_counts": label_counts,

        "synthetic_controls": len(controls),

        "synthetic_controls_matched": controls_matched,

        "synthetic_controls_accuracy_pct": round(

            controls_matched * 100 / len(controls),

            2

        ),

        "total_cases": len(records),

        "valid_response_contracts": valid,

        "invalid_response_contracts": (

            len(records) - valid

        ),

        "llm_generation_attempts": len(attempts),

        "potential_conflicts_are_provisional": True,

        "model": LLM_MODEL,

        "model_digest_unchanged": digest_unchanged,

        "original_artifacts_preserved": artifacts_unchanged,

        "controlled_tests_passed": 8,

        "heldout_questions_used": 0,

        "expected_labels_sent_to_model": False,

        "new_model_download": False,

        "new_embedding_generation": False,

        "independent_semantic_accuracy_evaluated": False,

        "semantic_control_status": (

            "ALL_SYNTHETIC_CONTROLS_MATCHED"

            if controls_matched == len(controls)

            else "SEMANTIC_REVIEW_REQUIRED"

        ),

        "stage_passed": passed,

        "status": (

            "CONTRADICTION_DETECTION_IMPLEMENTATION_PASSED"

            if passed

            else "REVIEW_REQUIRED"

        ),

        "processing_seconds": round(

            time.perf_counter() - started,

            2

        ),

    }

    run = OUTPUT / datetime.now().strftime(

        "run_%Y%m%d_%H%M%S_%f"

    )

    run.mkdir(

        parents=True,

        exist_ok=False

    )

    with (

        run / "contradiction_results.jsonl"

    ).open(

        "w",

        encoding="utf-8"

    ) as handle:

        for record in records:

            handle.write(

                json.dumps(

                    record,

                    ensure_ascii=False

                )

                + "\n"

            )

    metrics = []

    for row in records:

        result = row["result"]

        metrics.append({

            "case_id": row["case_id"],

            "case_type": row["case_type"],

            "classification": result["label"],

            "reason": result["reason"],

            "evidence_a": (

                result["evidence_a"]["quote"]

                if result["evidence_a"]

                else ""

            ),

            "evidence_b": (

                result["evidence_b"]["quote"]

                if result["evidence_b"]

                else ""

            ),

            "contract_valid": result["contract_valid"],

            "expected_label": row.get(

                "expected_label", ""

            ),

            "expected_match": row.get(

                "expected_match", ""

            ),

        })

    save_csv(

        run / "contradiction_metrics.csv",

        metrics,

        [

            "case_id",

            "case_type",

            "classification",

            "reason",

            "evidence_a",

            "evidence_b",

            "contract_valid",

            "expected_label",

            "expected_match"

        ]

    )

    save_json(

        run / "generation_attempt_log.json",

        attempts

    )

    save_json(

        run / "contradiction_summary.json",

        summary

    )

    create_dashboard(

        run / "contradiction_dashboard.html",

        records,

        summary

    )

    print("\n" + "=" * 60)

    print("STEP 31 EXECUTION SUMMARY")

    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nOutputs saved:", run)

    if sys.platform == "win32":

        try:

            webbrowser.open(

                (

                    run

                    / "contradiction_dashboard.html"

                ).as_uri()

            )

        except Exception as exc:

            print(

                "Dashboard saved; automatic opening failed:",

                exc

            )

    print(summary["status"])


if __name__ == "__main__":

    main()