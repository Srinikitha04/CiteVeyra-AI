
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import time
import webbrowser

from datetime import datetime
from pathlib import Path

from step27_multi_document_qa import load_corpus


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "human_review"

PROJECT = "CiteVeyra AI"
STEP = 46

DECISIONS = {"approve", "reject", "defer"}


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            digest.update(block)

    return digest.hexdigest()


def object_hash(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def save_json(path, value):
    Path(path).write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def save_csv(path, rows, fields):
    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


def esc(value):
    return html.escape(str(value), quote=True)


def latest_artifact(folder, summary_name, artifact_name):

    directory = ROOT / "outputs" / folder

    for run in sorted(
        directory.glob("run_*"),
        reverse=True
    ):
        summary_path = run / summary_name
        artifact_path = run / artifact_name

        if not summary_path.is_file():
            continue

        if not artifact_path.is_file():
            continue

        summary = read_json(summary_path)

        if summary.get("stage_passed") is True:
            return artifact_path

    raise RuntimeError(
        f"No passed artifact found: {folder}"
    )


def find_graph_records(value):

    if isinstance(value, dict):

        if (
            "review_candidates" in value
            and "round_history" in value
            and isinstance(
                value["review_candidates"],
                list
            )
        ):
            yield value
            return

        for child in value.values():
            yield from find_graph_records(child)

    elif isinstance(value, list):

        for child in value:
            yield from find_graph_records(child)


def verify_source(source, lookup):

    chunk_id = source.get("chunk_id")
    row = lookup.get(chunk_id)

    if row is None:
        return False

    quote = source.get("quote")

    if not isinstance(quote, str):
        return False

    if not quote.strip():
        return False

    try:
        page_matches = (
            int(source["pdf_page"])
            == int(row["page_number"])
        )
    except (KeyError, ValueError, TypeError):
        return False

    return all([
        source.get("document_id")
        == row.get("document_id"),

        source.get("source_sha256")
        == row.get("source_sha256"),

        page_matches,

        quote in row.get("text", "")
    ])


def validate_decision(decision, reviewer, reason):

    return (
        decision in DECISIONS
        and isinstance(reviewer, str)
        and len(reviewer.strip()) >= 2
        and isinstance(reason, str)
        and len(reason.strip()) >= 5
    )


def verify_item(item):

    payload = {
        key: value
        for key, value in item.items()
        if key != "item_sha256"
    }

    return (
        item.get("item_sha256")
        == object_hash(payload)
    )


def controlled_tests():

    row = {
        "chunk_id": "TEST_CHUNK",
        "document_id": "TEST_DOC",
        "page_number": 1,
        "source_sha256": "test_hash",
        "text": "Encrypted storage is required."
    }

    lookup = {"TEST_CHUNK": row}

    source = {
        "chunk_id": "TEST_CHUNK",
        "document_id": "TEST_DOC",
        "pdf_page": 1,
        "source_sha256": "test_hash",
        "quote": "Encrypted storage is required."
    }

    item = {
        "review_id": "TEST",
        "claim": "Controlled test claim"
    }

    item["item_sha256"] = object_hash(item)

    tests = {
        "valid_source_accepted":
            verify_source(source, lookup),

        "fabricated_quote_rejected":
            not verify_source(
                dict(source, quote="Cloud hosting"),
                lookup
            ),

        "wrong_document_rejected":
            not verify_source(
                dict(source, document_id="INVALID"),
                lookup
            ),

        "wrong_page_rejected":
            not verify_source(
                dict(source, pdf_page=999),
                lookup
            ),

        "wrong_hash_rejected":
            not verify_source(
                dict(source, source_sha256="invalid"),
                lookup
            ),

        "approve_decision_valid":
            validate_decision(
                "approve",
                "Reviewer",
                "Evidence supports the claim"
            ),

        "reject_decision_valid":
            validate_decision(
                "reject",
                "Reviewer",
                "Claim contradicts evidence"
            ),

        "defer_decision_valid":
            validate_decision(
                "defer",
                "Reviewer",
                "Additional evidence required"
            ),

        "invalid_decision_rejected":
            not validate_decision(
                "automatic",
                "Reviewer",
                "Invalid decision"
            ),

        "missing_reviewer_rejected":
            not validate_decision(
                "approve",
                "",
                "Evidence supports claim"
            ),

        "missing_reason_rejected":
            not validate_decision(
                "approve",
                "Reviewer",
                ""
            ),

        "item_integrity_verified":
            verify_item(item),

        "modified_item_rejected":
            not verify_item(
                dict(item, claim="Changed claim")
            )
    }

    for name, passed in tests.items():
        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):
        raise RuntimeError("Controlled tests failed")

    return tests


def build_queue(artifacts, lookup):

    queue = []
    rejected = []
    manifests = []

    for label, path in artifacts:

        artifact_hash = sha256_file(path)
        data = read_json(path)

        manifests.append({
            "origin": label,
            "path": str(path),
            "sha256": artifact_hash
        })

        records = list(find_graph_records(data))

        if not records:
            raise RuntimeError(
                f"No graph records found in {path.name}"
            )

        for record in records:

            candidates = record["review_candidates"]

            if not candidates:
                continue

            history = record["round_history"]

            if not history:
                raise RuntimeError(
                    "Missing research round history"
                )

            verification = (
                history[-1].get("verification") or {}
            )

            sources = (
                verification.get("verified_sources") or []
            )

            source_map = {
                source.get("source_id"): source
                for source in sources
                if isinstance(source, dict)
            }

            for candidate in candidates:

                if not isinstance(candidate, dict):
                    raise RuntimeError(
                        "Invalid review candidate"
                    )

                claim = candidate.get("claim")
                source_ids = candidate.get("source_ids")

                case_id = record.get(
                    "case_id",
                    record.get("question_id", "UNKNOWN")
                )

                failure = None

                if (
                    not isinstance(claim, str)
                    or not claim.strip()
                ):
                    failure = "Missing claim"

                elif (
                    not isinstance(source_ids, list)
                    or not source_ids
                    or not all(
                        isinstance(sid, str)
                        for sid in source_ids
                    )
                ):
                    failure = "Missing source identifiers"

                elif len(source_ids) != len(set(source_ids)):
                    failure = "Duplicate source identifiers"

                elif any(
                    sid not in source_map
                    for sid in source_ids
                ):
                    failure = "Unknown citation"

                else:

                    selected = [
                        source_map[sid]
                        for sid in source_ids
                    ]

                    if not all(
                        verify_source(source, lookup)
                        for source in selected
                    ):
                        failure = "Source integrity failed"

                if failure:

                    rejected.append({
                        "origin": label,
                        "case_id": case_id,
                        "claim": claim,
                        "reason": failure
                    })

                    continue

                review_id = (
                    f"REV{len(queue) + 1:03d}"
                )

                item = {
                    "review_id": review_id,
                    "origin": label,
                    "case_id": case_id,
                    "question": record.get("question", ""),
                    "claim": claim,
                    "source_ids": source_ids,
                    "sources": selected,
                    "source_artifact": str(path),
                    "source_artifact_sha256": artifact_hash,
                    "decision": "pending",
                    "human_semantic_review_completed": False,
                    "automatic_publication_allowed": False
                }

                item["item_sha256"] = object_hash(item)

                queue.append(item)

    return queue, rejected, manifests


def make_dashboard(run, queue, summary, decisions=None):

    decisions = decisions or []

    decision_map = {
        row["review_id"]: row
        for row in decisions
    }

    cards = []

    for item in queue:

        decision_data = decision_map.get(
            item["review_id"],
            {}
        )

        status = decision_data.get(
            "decision",
            "pending"
        )

        evidence_html = []

        for source in item["sources"]:

            link = source.get("pdf_link", "")

            link_html = ""

            if (
                isinstance(link, str)
                and link.startswith("file:///")
            ):
                link_html = (
                    f'<a href="{esc(link)}">'
                    "Open source PDF</a>"
                )

            evidence_html.append(f"""
                <div class="evidence">
                    <b>
                        [{esc(source.get("source_id"))}]
                        {esc(source.get("title", ""))}
                    </b>

                    <p>
                        PDF page:
                        {esc(source["pdf_page"])}
                        |
                        {esc(source["document_id"])}
                    </p>

                    <blockquote>
                        {esc(source["quote"])}
                    </blockquote>

                    {link_html}
                </div>
            """)

        reason = decision_data.get(
            "reason",
            "Awaiting explicit human review"
        )

        cards.append(f"""
            <section>
                <span class="tag">
                    {esc(item["review_id"])}
                    |
                    {esc(item["case_id"])}
                </span>

                <span class="status">
                    {esc(status.upper())}
                </span>

                <p>{esc(item["origin"])}</p>

                <h2>{esc(item["question"])}</h2>

                <h3>Claim to review</h3>

                <div class="claim">
                    {esc(item["claim"])}
                </div>

                <details open>
                    <summary>
                        Source evidence
                        ({len(item["sources"])})
                    </summary>

                    {''.join(evidence_html)}
                </details>

                <p>
                    <b>Review reason:</b>
                    {esc(reason)}
                </p>
            </section>
        """)

    command = (
        'python scripts\\step46_human_in_the_loop.py '
        f'--review "{run}"'
    )

    document = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>CiteVeyra AI | Human Review</title>

<style>
*{{box-sizing:border-box}}
body{{
    margin:0;
    background:#09111f;
    color:#e2e8f0;
    font-family:Arial,sans-serif;
    line-height:1.6
}}
main{{
    max-width:1150px;
    margin:auto;
    padding:36px 24px
}}
h1{{color:#67e8f9;font-size:40px;margin-bottom:0}}
h2{{font-size:23px}}
h3{{color:#93c5fd}}
.subtitle{{color:#94a3b8}}
section,.panel{{
    background:#111d30;
    border:1px solid #253850;
    border-radius:16px;
    padding:24px;
    margin:20px 0
}}
.stats{{
    display:grid;
    grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
    gap:14px
}}
.metric{{
    background:#17263d;
    padding:20px;
    border-radius:12px
}}
.metric b{{
    display:block;
    color:#67e8f9;
    font-size:28px
}}
.tag{{color:#94a3b8}}
.status{{
    color:#fbbf24;
    background:#382c16;
    border-radius:8px;
    padding:5px 12px;
    margin-left:10px
}}
.claim{{
    background:#172b45;
    border-left:4px solid #38bdf8;
    padding:18px;
    border-radius:6px
}}
.evidence{{
    background:#0c1728;
    margin-top:14px;
    border-radius:10px;
    padding:18px
}}
details{{margin-top:20px}}
summary{{cursor:pointer;color:#67e8f9}}
blockquote{{
    margin:10px 0;
    border-left:3px solid #475569;
    padding-left:15px
}}
a{{color:#67e8f9}}
pre{{
    white-space:pre-wrap;
    overflow-wrap:anywhere;
    background:#080f1c;
    padding:18px;
    border-radius:10px
}}
</style>
</head>

<body>
<main>

<h1>CiteVeyra AI</h1>

<h2>Human-in-the-Loop Review</h2>

<p class="subtitle">
Beyond documents. Grounded in evidence.
</p>

<div class="panel">
    <h3>{esc(summary["status"])}</h3>

    <div class="stats">

        <div class="metric">
            Review candidates
            <b>{len(queue)}</b>
        </div>

        <div class="metric">
            Approved
            <b>{sum(
                x.get("decision") == "approve"
                for x in decisions
            )}</b>
        </div>

        <div class="metric">
            Rejected
            <b>{sum(
                x.get("decision") == "reject"
                for x in decisions
            )}</b>
        </div>

        <div class="metric">
            Pending / deferred
            <b>{len(queue) - sum(
                x.get("decision") in {"approve", "reject"}
                for x in decisions
            )}</b>
        </div>

    </div>

    <p>
        Exact source matching is not semantic correctness.
        Human decisions are required.
        Automatic factual publication remains disabled.
    </p>

    <a href="review_queue.json">Review queue</a>
    |
    <a href="review_queue.csv">CSV</a>
    |
    <a href="human_review_summary.json">Summary</a>
</div>

{''.join(cards)}

<div class="panel">
    <h2>Submit review decisions</h2>

    <p>
        Inspect each claim against its source evidence.
        Execute the following command in CMD to record
        human decisions.
    </p>

    <pre>{esc(command)}</pre>
</div>

<div class="panel">
    <h2>Execution Summary</h2>

    <pre>{esc(json.dumps(summary, indent=2))}</pre>
</div>

</main>
</body>
</html>
"""

    path = run / "human_review_dashboard.html"

    path.write_text(
        document,
        encoding="utf-8"
    )

    return path


def prepare_review():

    started = time.perf_counter()

    print("=" * 60)
    print(PROJECT.upper())
    print("STEP 46 - HUMAN-IN-THE-LOOP REVIEW")
    print("=" * 60)

    tests = controlled_tests()

    rows, vectors, documents, model_path, tracked = (
        load_corpus()
    )

    lookup = {
        row["chunk_id"]: row
        for row in rows
    }

    artifacts = [

        (
            "Step 41 - Multi-Agent Collaboration",

            latest_artifact(
                "multi_agent_collaboration",
                "multi_agent_summary.json",
                "multi_agent_results.json"
            )
        ),

        (
            "Step 42 - Agentic RAG Evaluation",

            latest_artifact(
                "agentic_rag_evaluation",
                "agentic_evaluation_summary.json",
                "agentic_evaluation_results.json"
            )
        )
    ]

    queue, rejected, manifests = build_queue(
        artifacts,
        lookup
    )

    if not queue:
        raise RuntimeError(
            "No valid review candidates recovered"
        )

    source_integrity = all(
        verify_source(source, lookup)
        for item in queue
        for source in item["sources"]
    )

    artifact_integrity = all(
        sha256_file(item["path"])
        == item["sha256"]
        for item in manifests
    )

    queue_integrity = all(
        verify_item(item)
        for item in queue
    )

    stage_passed = (
        all(tests.values())
        and source_integrity
        and artifact_integrity
        and queue_integrity
        and not rejected
    )

    run = OUTPUT / f"run_{timestamp()}"
    run.mkdir(parents=True, exist_ok=False)

    summary = {
        "project": PROJECT,
        "step": STEP,
        "documents": len(documents),
        "indexed_chunks": len(rows),
        "input_artifacts": len(artifacts),
        "review_candidates": len(queue),
        "pending_reviews": len(queue),
        "approved_reviews": 0,
        "rejected_reviews": 0,
        "deferred_reviews": 0,
        "invalid_candidates": len(rejected),
        "verified_citation_references": sum(
            len(item["sources"])
            for item in queue
        ),
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests": tests,
        "source_integrity_verified": source_integrity,
        "queue_item_integrity_verified": queue_integrity,
        "original_artifacts_preserved": artifact_integrity,
        "human_review_completed": False,
        "automatic_approval_enabled": False,
        "automatic_factual_answer_publication": False,
        "llm_generation_used": False,
        "new_model_download_requested": False,
        "corpus_embeddings_regenerated": False,
        "heldout_questions_used": 0,
        "independent_semantic_accuracy_evaluated": False,
        "stage_passed": stage_passed,
        "status": (
            "HUMAN_REVIEW_QUEUE_IMPLEMENTATION_PASSED"
            if stage_passed
            else "REVIEW_REQUIRED"
        ),
        "processing_seconds": round(
            time.perf_counter() - started, 2
        )
    }

    save_json(run / "review_queue.json", queue)

    save_json(
        run / "artifact_manifest.json",
        manifests
    )

    save_json(
        run / "invalid_candidates.json",
        rejected
    )

    save_json(
        run / "human_review_summary.json",
        summary
    )

    save_csv(
        run / "review_queue.csv",
        [
            {
                **item,
                "source_ids": ", ".join(
                    item["source_ids"]
                )
            }
            for item in queue
        ],
        [
            "review_id",
            "origin",
            "case_id",
            "question",
            "claim",
            "source_ids",
            "decision",
            "item_sha256"
        ]
    )

    save_json(
        run / "queue_integrity.json",
        {
            "queue_sha256":
                sha256_file(run / "review_queue.json"),

            "manifest_sha256":
                sha256_file(
                    run / "artifact_manifest.json"
                )
        }
    )

    dashboard = make_dashboard(
        run,
        queue,
        summary
    )

    print(json.dumps(summary, indent=2))
    print(f"\nOutputs saved: {run}")
    print(summary["status"])

    webbrowser.open(dashboard.resolve().as_uri())


def collect_reviews(run):

    run = Path(run).resolve()

    if run.parent != OUTPUT.resolve():
        raise ValueError(
            "Invalid review run directory"
        )

    integrity = read_json(
        run / "queue_integrity.json"
    )

    if (
        sha256_file(run / "review_queue.json")
        != integrity["queue_sha256"]
    ):
        raise RuntimeError(
            "Review queue integrity failed"
        )

    if (
        sha256_file(run / "artifact_manifest.json")
        != integrity["manifest_sha256"]
    ):
        raise RuntimeError(
            "Manifest integrity failed"
        )

    queue = read_json(
        run / "review_queue.json"
    )

    manifests = read_json(
        run / "artifact_manifest.json"
    )

    for artifact in manifests:

        if (
            sha256_file(artifact["path"])
            != artifact["sha256"]
        ):
            raise RuntimeError(
                "Original artifact changed"
            )

    rows, _, _, _, _ = load_corpus()

    lookup = {
        row["chunk_id"]: row
        for row in rows
    }

    for item in queue:

        if not verify_item(item):
            raise RuntimeError(
                "Review item modified"
            )

        if not all(
            verify_source(source, lookup)
            for source in item["sources"]
        ):
            raise RuntimeError(
                "Review source integrity failed"
            )

    print("\nHUMAN SEMANTIC REVIEW")
    print("Read the claim and source excerpts carefully.")
    print("Approve only when evidence supports the claim.")
    print("Reject unsupported or contradicted claims.")
    print("Defer when uncertain.\n")

    reviewer = input(
        "Enter reviewer name: "
    ).strip()

    if len(reviewer) < 2:
        raise ValueError("Reviewer name required")

    decisions = []

    for item in queue:

        print("\n" + "=" * 70)

        print("Review ID:", item["review_id"])
        print("Question:", item["question"])
        print("Claim:", item["claim"])

        for source in item["sources"]:

            print(
                f"\n[{source.get('source_id')}] "
                f"{source.get('title')} "
                f"| PDF page {source['pdf_page']}"
            )

            print(source["quote"])

            print(
                "PDF:",
                source.get("pdf_link", "")
            )

        while True:

            decision = input(
                "\nDecision "
                "[approve/reject/defer]: "
            ).strip().lower()

            reason = input(
                "Reason for decision: "
            ).strip()

            if not validate_decision(
                decision,
                reviewer,
                reason
            ):
                print(
                    "Invalid decision or missing reason."
                )
                continue

            if decision in {"approve", "reject"}:

                confirmation = input(
                    "Type VERIFIED to confirm that you "
                    "personally reviewed the evidence: "
                ).strip()

                if confirmation != "VERIFIED":
                    print(
                        "Review not confirmed. Try again "
                        "or select defer."
                    )
                    continue

            break

        decisions.append({
            "review_id": item["review_id"],
            "case_id": item["case_id"],
            "claim": item["claim"],
            "decision": decision,
            "reviewer": reviewer,
            "reason": reason,
            "reviewed_at":
                datetime.now().astimezone().isoformat(),
            "item_sha256": item["item_sha256"],
            "human_review_attested":
                decision in {"approve", "reject"},
            "automatic_publication_allowed": False
        })

    complete = all(
        item["decision"] in {"approve", "reject"}
        for item in decisions
    )

    review_time = timestamp()

    decision_path = (
        run / f"review_decisions_{review_time}.json"
    )

    save_json(decision_path, decisions)

    save_csv(
        run / f"review_decisions_{review_time}.csv",
        decisions,
        [
            "review_id",
            "case_id",
            "claim",
            "decision",
            "reviewer",
            "reason",
            "reviewed_at",
            "item_sha256",
            "human_review_attested",
            "automatic_publication_allowed"
        ]
    )

    result = {
        "project": PROJECT,
        "step": STEP,
        "reviewer": reviewer,
        "review_candidates": len(queue),
        "approved_reviews": sum(
            item["decision"] == "approve"
            for item in decisions
        ),
        "rejected_reviews": sum(
            item["decision"] == "reject"
            for item in decisions
        ),
        "deferred_reviews": sum(
            item["decision"] == "defer"
            for item in decisions
        ),
        "human_review_completed": complete,
        "review_decisions_sha256":
            sha256_file(decision_path),
        "automatic_factual_answer_publication": False,
        "independent_benchmark_completed": False,
        "status": (
            "HUMAN_REVIEW_COMPLETED"
            if complete
            else "HUMAN_REVIEW_PARTIAL"
        )
    }

    save_json(
        run / f"review_session_{review_time}.json",
        result
    )

    print(json.dumps(result, indent=2))
    print("Decision audit saved:", decision_path)

    dashboard = make_dashboard(
        run,
        queue,
        result,
        decisions
    )

    webbrowser.open(dashboard.resolve().as_uri())


def main():

    parser = argparse.ArgumentParser(
        description="CiteVeyra AI Human Review"
    )

    parser.add_argument(
        "--review",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if args.review is None:
        prepare_review()
    else:
        collect_reviews(args.review)


if __name__ == "__main__":
    main()
