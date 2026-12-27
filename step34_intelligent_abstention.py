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

from step29_document_summarization import (
    save_json,
    save_csv,
)

from step33_structured_answer_generation import (
    prepare_sources,
    validate_answer,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "structured_answer_generation"

OUTPUT = ROOT / "outputs" / "intelligent_abstention"

MIN_LEXICAL_SUPPORT = 0.60

STOP = set(

    "a an the of in on at to for by with as and or "
    "is are was were be been being that this these "
    "those it its they their them what about how "
    "does do did can could should would will explain "
    "tell me please more regarding from which when "
    "where who why".split()

)


def require(condition, message):

    if not condition:

        raise ValueError(message)


def read_json(path):

    return json.loads(

        path.read_text(encoding="utf-8-sig")

    )


def sha256(path):

    return hashlib.sha256(

        path.read_bytes()

    ).hexdigest()


def latest_answer_run():

    require(

        INPUT.is_dir(),

        "Step 33 output directory missing"

    )

    for folder in sorted(

        INPUT.glob("run_*"),

        reverse=True

    ):

        summary = (

            folder / "structured_answer_summary.json"

        )

        results = (

            folder / "structured_answer_results.json"

        )

        if summary.is_file() and results.is_file():

            if read_json(summary).get("stage_passed"):

                return folder

    raise ValueError(

        "No completed structured answer experiment found"

    )


def words(text):

    return set(

        re.findall(

            r"[a-z0-9]+(?:\.[0-9]+)?",

            text.casefold()

        )

    )


def content(text):

    output = set()

    for word in words(text) - STOP:

        if len(word) > 4 and word.endswith("ies"):

            word = word[:-3] + "y"

        elif (

            len(word) > 3

            and word.endswith("s")

            and not word.endswith("ss")

        ):

            word = word[:-1]

        output.add(word)

    return output


def numbers(text):

    return set(

        re.findall(

            r"\b\d+(?:\.\d+)?\b",

            text

        )

    )


def negative(text):

    return bool(

        re.search(

            r"\b(not|never|cannot|prohibited|forbidden|without)\b|n’t\b",

            text.casefold()

        )

    )


def evidence_windows(text):

    spans = [

        match.group()

        for match in re.finditer(

            r"\S+",

            text

        )

    ]

    return [

        " ".join(spans[i:i + 45])

        for i in range(0, len(spans), 35)

    ] or [""]


def check_claim(

    claim,

    source,

    focus,

    required_document

):

    claim_terms = content(claim)

    source_text = source["quote"]

    windows = evidence_windows(source_text)

    def coverage(window):

        return (

            len(claim_terms & content(window))

            / max(1, len(claim_terms))

        )

    best_window = max(

        windows,

        key=coverage

    )

    score = coverage(best_window)

    reasons = []

    if (

        required_document

        and source["document_id"] != required_document

    ):

        reasons.append(

            "wrong_document_or_version"

        )

    if focus and (

        not focus.issubset(content(claim))

        or not focus.issubset(content(source_text))

    ):

        reasons.append(

            "missing_question_focus"

        )

    if not numbers(claim).issubset(

        numbers(best_window + " " + source["title"])

    ):

        reasons.append(

            "unsupported_numeric_claim"

        )

    if negative(claim) != negative(best_window):

        reasons.append(

            "negation_mismatch"

        )

    if (

        not claim_terms

        or score < MIN_LEXICAL_SUPPORT

    ):

        reasons.append(

            "weak_lexical_support"

        )

    return {

        "accepted": not reasons,

        "lexical_support": round(score, 4),

        "rejection_reasons": reasons,

        "diagnostic_matching_window": best_window,

    }


def controlled_tests():

    source = {

        "document_id": "D1",

        "title": "Retention Policy 2024",

        "quote": (

            "Access logs must be retained for 90 days."

        ),

    }

    base = "Access logs must be retained for 90 days."

    assert check_claim(

        base,

        source,

        {"log"},

        "D1"

    )["accepted"]

    print("PASS - supported_claim_accepted")

    assert "wrong_document_or_version" in check_claim(

        base,

        source,

        set(),

        "D2"

    )["rejection_reasons"]

    print("PASS - wrong_document_rejected")

    assert "missing_question_focus" in check_claim(

        base,

        source,

        {"encryption"},

        "D1"

    )["rejection_reasons"]

    print("PASS - irrelevant_claim_rejected")

    assert "unsupported_numeric_claim" in check_claim(

        "Access logs must be retained for 30 days.",

        source,

        set(),

        "D1"

    )["rejection_reasons"]

    print("PASS - unsupported_number_rejected")

    assert "negation_mismatch" in check_claim(

        "Access logs must not be retained for 90 days.",

        source,

        set(),

        "D1"

    )["rejection_reasons"]

    print("PASS - negation_mismatch_rejected")

    assert "weak_lexical_support" in check_claim(

        "Servers require encryption and backup.",

        source,

        set(),

        "D1"

    )["rejection_reasons"]

    print("PASS - weak_evidence_rejected")

    assert evidence_windows("") == [""]

    print("PASS - empty_evidence_handled")

    assert "practice" in content("practices")

    print("PASS - basic_term_normalization")

    print("\nALL 8 CONTROLLED TESTS PASSED")


def normalized_title(text):

    return " ".join(

        re.findall(

            r"[a-z0-9]+(?:\.[0-9]+)?",

            text.casefold()

        )

    )


def required_document_from_topic(

    topic,

    document_titles

):

    normalized = " " + normalized_title(topic) + " "

    matches = [

        (doc_id, title)

        for doc_id, title in document_titles.items()

        if (

            " " + normalized_title(title) + " "

        ) in normalized

    ]

    if len(matches) == 1:

        return matches[0][0]

    return None


def question_focus(row):

    question = row["question"]

    topic = row.get(

        "remembered_topic",

        ""

    )

    if topic and question != topic:

        focus = content(question)

        focus -= {

            "question",

            "detail",

            "information",

            "example",

        }

        return focus

    return set()


def audit_record(row, sources, document_titles):

    result = row["result"]

    previous_answer = row["answer"]

    required_document = required_document_from_topic(

        row.get("remembered_topic", ""),

        document_titles

    )

    focus = question_focus(row)

    output = {

        "case_id": row["case_id"],

        "session_id": row["session_id"],

        "question": row["question"],

        "remembered_topic": row.get(

            "remembered_topic",

            ""

        ),

        "required_document": required_document,

        "question_focus": sorted(focus),

        "previous_status": result["status"],

        "previous_answer": previous_answer,

        "sources": sources,

        "claim_audit": [],

        "retained_claims": [],

    }

    if result["status"] == "clarification":

        output["final_status"] = "clarification"

        output["final_answer"] = (

            "Please specify the document or topic."

        )

        return output

    if result["status"] == "abstain":

        output["final_status"] = "abstain"

        output["final_answer"] = (

            "Insufficient evidence."

        )

        return output

    original_contract = {

        "status": result["status"],

        "points": result["points"],

        "limitations": result["limitations"],

    }

    validate_answer(

        original_contract,

        sources

    )

    lookup = {

        source["source_id"]: source

        for source in sources

    }

    for point in result["points"]:

        source = lookup[point["source_id"]]

        audit = check_claim(

            point["claim"],

            source,

            focus,

            required_document

        )

        record = {

            "case_id": row["case_id"],

            "claim": point["claim"],

            "source_id": point["source_id"],

            "source_document": source["document_id"],

            "source_page": source["pdf_page"],

            **audit,

        }

        output["claim_audit"].append(record)

        if audit["accepted"]:

            output["retained_claims"].append(

                point

            )

    accepted = output["retained_claims"]

    total = len(output["claim_audit"])

    if not accepted:

        output["final_status"] = "abstain"

        output["final_answer"] = (

            "Insufficient evidence to provide "

            "a supported answer."

        )

    elif len(accepted) < total:

        output["final_status"] = "partial_answer"

        output["final_answer"] = "\n".join(

            f'{i}. {point["claim"]} [{point["source_id"]}]'

            for i, point in enumerate(accepted, 1)

        )

        output["final_answer"] += (

            "\n\nSome details were withheld because "

            "they did not pass evidence checks."

        )

    else:

        output["final_status"] = "provisional_answer"

        output["final_answer"] = "\n".join(

            f'{i}. {point["claim"]} [{point["source_id"]}]'

            for i, point in enumerate(accepted, 1)

        )

    return output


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

<title>CiteVeyra AI | Intelligent Abstention</title>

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

.answer {
    background: #164e63;
    padding: 18px;
    border-radius: 12px;
    white-space: pre-wrap;
}

.accepted {
    border-left: 4px solid #4ade80;
    padding: 16px;
    margin: 12px 0;
    background: #052e16;
}

.rejected {
    border-left: 4px solid #f87171;
    padding: 16px;
    margin: 12px 0;
    background: #450a0a;
}

summary {
    cursor: pointer;
    color: #67e8f9;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

</style>

</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>Intelligent Abstention & Evidence Sufficiency</h2>

<p>
Heuristic evidence screening.
Passing a check does not establish semantic entailment.
</p>

"""

    page += (

        '<section>'

        f'<h2>{e(summary["status"])}</h2>'

        f'<p>Claims reviewed: {summary["reviewed_claims"]}</p>'

        f'<p>Claims retained: {summary["retained_claims"]}</p>'

        f'<p>Claims rejected: {summary["rejected_claims"]}</p>'

        '</section>'

    )

    for row in records:

        page += (

            '<section>'

            f'<h2>{e(row["case_id"])}</h2>'

            f'<h3>{e(row["question"])}</h3>'

            f'<p>Required document: '

            f'{e(row["required_document"])}</p>'

            f'<p>Question focus: '

            f'{e(row["question_focus"])}</p>'

            f'<p>Final status: '

            f'{e(row["final_status"])}</p>'

            f'<div class="answer">'

            f'{e(row["final_answer"])}</div>'

            '<details>'

            '<summary>Original provisional answer</summary>'

            f'<pre>{e(row["previous_answer"])}</pre>'

            '</details>'

        )

        source_lookup = {

            s["source_id"]: s

            for s in row["sources"]

        }

        for audit in row["claim_audit"]:

            style = (

                "accepted"

                if audit["accepted"]

                else "rejected"

            )

            source = source_lookup[

                audit["source_id"]

            ]

            page += (

                f'<div class="{style}">'

                f'<b>{e(style.upper())}</b>'

                f'<p>{e(audit["claim"])}</p>'

                f'<p>Lexical support: '

                f'{audit["lexical_support"]:.2f}</p>'

                f'<p>Reasons: '

                f'{e(audit["rejection_reasons"])}</p>'

                f'<p>Diagnostic matching text: '

                f'{e(audit["diagnostic_matching_window"])}</p>'

                f'<a href="{e(source["pdf_link"])}">'

                f'Open {e(source["document_id"])} · '

                f'PDF page {source["pdf_page"]}</a>'

                '</div>'

            )

        page += '</section>'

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

    print("STEP 34 - INTELLIGENT ABSTENTION")

    print("=" * 60)

    controlled_tests()

    if "--self-test" in sys.argv:

        return

    source_run = latest_answer_run()

    summary_path = (

        source_run / "structured_answer_summary.json"

    )

    results_path = (

        source_run / "structured_answer_results.json"

    )

    original_hashes = {

        str(summary_path): sha256(summary_path),

        str(results_path): sha256(results_path),

    }

    baseline = read_json(summary_path)

    records = read_json(results_path)

    require(

        len(records) == baseline["processed_turns"],

        "Structured answer count mismatch"

    )

    import step27_multi_document_qa as previous

    (

        rows,

        vectors,

        document_rows,

        model_path,

        tracked

    ) = previous.load_corpus()

    documents = previous.load_documents()

    lookup = {

        row["chunk_id"]: row

        for row in rows

    }

    require(

        len(lookup) == len(rows),

        "Duplicate corpus chunk IDs"

    )

    document_titles = {

        row["document_id"]: row["title"]

        for row in rows

    }

    print("\nStep 33 artifacts verified.")

    print("No new model generation will be performed.")

    audited = []

    for row in records:

        print(

            "\nAuditing:",

            row["case_id"]

        )

        sources = prepare_sources(

            row["sources"],

            lookup,

            documents

        )

        require(

            [

                s["source_id"]

                for s in sources

            ] == [

                s["source_id"]

                for s in row["sources"]

            ],

            "Source ID readback mismatch"

        )

        result = audit_record(

            row,

            sources,

            document_titles

        )

        audited.append(result)

        print(

            "Previous status:",

            result["previous_status"]

        )

        print(

            "Final status:",

            result["final_status"]

        )

        print(

            "Retained claims:",

            len(result["retained_claims"])

        )

        for claim in result["claim_audit"]:

            print(

                "ACCEPTED"

                if claim["accepted"]

                else "REJECTED",

                "|",

                claim["lexical_support"],

                "|",

                claim["rejection_reasons"]

            )

    audits = [

        claim

        for row in audited

        for claim in row["claim_audit"]

    ]

    retained = sum(

        claim["accepted"]

        for claim in audits

    )

    rejected = len(audits) - retained

    status_counts = dict(

        Counter(

            row["final_status"]

            for row in audited

        )

    )

    reasons = dict(

        Counter(

            reason

            for claim in audits

            for reason in claim["rejection_reasons"]

        )

    )

    artifacts_unchanged = all(

        sha256(Path(path)) == digest

        for path, digest

        in original_hashes.items()

    )

    accounting_verified = (

        len(audits) == baseline["published_claims"]

        and retained + rejected == len(audits)

        and len(audited) == len(records)

        and sum(status_counts.values()) == len(records)

    )

    passed = (

        accounting_verified

        and artifacts_unchanged

    )

    summary = {

        "project": "CiteVeyra AI",

        "step": 34,

        "original_structured_answer_run": str(source_run),

        "processed_turns": len(audited),

        "previous_answered": baseline["answered"],

        "reviewed_claims": len(audits),

        "retained_claims": retained,

        "rejected_claims": rejected,

        "minimum_lexical_support": MIN_LEXICAL_SUPPORT,

        "final_status_counts": status_counts,

        "rejection_reason_counts": reasons,

        "provisional_answers": status_counts.get(

            "provisional_answer", 0

        ),

        "partial_answers": status_counts.get(

            "partial_answer", 0

        ),

        "abstentions": status_counts.get(

            "abstain", 0

        ),

        "clarifications": status_counts.get(

            "clarification", 0

        ),

        "source_artifacts_verified": True,

        "original_artifacts_preserved": artifacts_unchanged,

        "accounting_verified": accounting_verified,

        "controlled_tests_passed": 8,

        "new_model_download": False,

        "new_llm_generation": False,

        "corpus_embeddings_regenerated": False,

        "heldout_questions_used": 0,

        "semantic_entailment_verified": False,

        "independent_hallucination_rate_evaluated": False,

        "stage_passed": passed,

        "status": (

            "INTELLIGENT_ABSTENTION_IMPLEMENTATION_PASSED"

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

    save_json(

        run / "abstention_results.json",

        audited

    )

    save_json(

        run / "abstention_summary.json",

        summary

    )

    claim_rows = []

    for claim in audits:

        claim_rows.append({

            **claim,

            "rejection_reasons": "; ".join(

                claim["rejection_reasons"]

            ),

        })

    save_csv(

        run / "claim_verification_metrics.csv",

        claim_rows,

        [

            "case_id",

            "claim",

            "source_id",

            "source_document",

            "source_page",

            "accepted",

            "lexical_support",

            "rejection_reasons",

            "diagnostic_matching_window"

        ]

    )

    save_csv(

        run / "final_answer_metrics.csv",

        audited,

        [

            "case_id",

            "session_id",

            "question",

            "required_document",

            "previous_status",

            "final_status",

            "final_answer"

        ]

    )

    create_dashboard(

        run / "intelligent_abstention_dashboard.html",

        audited,

        summary

    )

    print("\n" + "=" * 60)

    print("STEP 34 EXECUTION SUMMARY")

    print("=" * 60)

    print(

        json.dumps(

            summary,

            indent=2

        )

    )

    print("\nOutputs saved:", run)

    if sys.platform == "win32":

        try:

            webbrowser.open(

                (

                    run

                    / "intelligent_abstention_dashboard.html"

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