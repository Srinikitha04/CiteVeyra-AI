
import csv
import hashlib
import html
import json
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

from datetime import datetime
from pathlib import Path

from step54_citation_pdf_viewer import CitationPDFViewer


ROOT = Path(__file__).resolve().parents[1]

FROZEN = (
    ROOT / "outputs" / "evaluation_dataset"
    / "run_20261225_154308_763244"
    / "frozen_20261225_155358_638970"
)

OUTPUT = ROOT / "outputs" / "heldout_evaluation"

EXPECTED_COUNT = 13

DEV_HASH = (
    "f454251719fdcd409790775c4e825bbb568"
    "ed5e75e6dd1c4312d711f4496b8b4"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]


def load_frozen_dataset():

    dev = FROZEN / "development.jsonl"

    if not dev.is_file():
        raise FileNotFoundError(dev)

    if sha256(dev) != DEV_HASH:
        raise RuntimeError(
            "Frozen development hash mismatch"
        )

    candidates = [
        p for p in FROZEN.glob("*.jsonl")
        if "test" in p.stem.lower()
        or "held" in p.stem.lower()
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Cannot uniquely identify held-out file: "
            f"{[p.name for p in candidates]}"
        )

    test_file = candidates[0]
    digest = sha256(test_file)

    manifests = (
        list(FROZEN.glob("*.json"))
        + list(FROZEN.parent.glob("*.json"))
    )

    hash_verified = any(
        digest in p.read_text(encoding="utf-8-sig")
        for p in manifests
    )

    if not hash_verified:
        raise RuntimeError(
            "Held-out hash not found in frozen metadata"
        )

    rows = read_jsonl(test_file)

    if len(rows) != EXPECTED_COUNT:
        raise RuntimeError(
            f"Expected 13 questions; found {len(rows)}"
        )

    ids = [r["question_id"] for r in rows]

    if len(set(ids)) != len(ids):
        raise RuntimeError("Duplicate question IDs")

    dev_rows = read_jsonl(dev)

    normalize = lambda s: " ".join(
        s.casefold().split()
    )

    dev_questions = {
        normalize(r["question"]) for r in dev_rows
    }

    if any(
        normalize(r["question"]) in dev_questions
        for r in rows
    ):
        raise RuntimeError(
            "Development and held-out question overlap"
        )

    for row in rows:
        if not row["question"].strip():
            raise RuntimeError("Empty question")

    return test_file, digest, rows


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port, endpoint, payload=None, timeout=300):

    data = None

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{endpoint}",
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST" if data is not None else "GET"
    )

    with urllib.request.urlopen(
        req, timeout=timeout
    ) as response:
        return json.loads(response.read())


def wait_for_backend(process, port):

    deadline = time.monotonic() + 240

    while time.monotonic() < deadline:

        if process.poll() is not None:
            raise RuntimeError("Backend stopped unexpectedly")

        try:
            return request(
                port, "/health", timeout=3
            )
        except Exception:
            time.sleep(2)

    raise TimeoutError("Backend startup timeout")


def question_payload(spec, endpoint, question):

    schema = spec["paths"][endpoint]["post"][
        "requestBody"
    ]["content"]["application/json"]["schema"]

    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        schema = spec["components"]["schemas"][name]

    properties = schema.get("properties", {})

    for field in ("question", "query"):
        if field in properties:
            return {field: question}

    raise RuntimeError(
        f"Unrecognized API request schema: {endpoint}"
    )


def verify_reference(viewer, source):

    try:

        chunk_id = source["chunk_id"]

        if not chunk_id.startswith("DOC"):
            return False

        verified = viewer.verify_citation(chunk_id)

        if verified.get("pdf_integrity_verified") is not True:
            return False

        if verified.get("indexed_source_verified") is not True:
            return False

        for field in ("document_id", "pdf_page"):
            if field in source:
                if source[field] != verified.get(field):
                    return False

        if source.get("exact_source_match") is False:
            return False

        quote = source.get("quote")

        if quote and quote not in verified.get(
            "source_text", ""
        ):
            return False

        return True

    except Exception:
        return False


def csv_safe(value):

    text = str(value)

    if text.lstrip().startswith(
        ("=", "+", "-", "@")
    ):
        return "'" + text

    return text


def create_review_csv(run, results):

    fields = [
        "question_id",
        "question",
        "reference_requirements",
        "response_status",
        "provisional_findings",
        "retrieved_chunk_ids",
        "retrieval_relevance",
        "answer_correctness",
        "citation_semantic_support",
        "reviewer_notes"
    ]

    with (run / "human_review.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()

        for row in results:

            record = {
                "question_id": row["question_id"],
                "question": row["question"],
                "reference_requirements": json.dumps(
                    row["reference_requirements"],
                    ensure_ascii=False
                ),
                "response_status": row.get("status"),
                "provisional_findings": json.dumps(
                    row.get("answer", {}).get(
                        "provisional_findings", []
                    ),
                    ensure_ascii=False
                ),
                "retrieved_chunk_ids": ", ".join(
                    s.get("chunk_id", "")
                    for s in row.get("sources", [])
                ),
                "retrieval_relevance": "",
                "answer_correctness": "",
                "citation_semantic_support": "",
                "reviewer_notes": ""
            }

            writer.writerow({
                key: csv_safe(value)
                for key, value in record.items()
            })


def create_dashboard(run, summary, results):

    def esc(value):
        return html.escape(str(value))

    cards = ""

    for label, value in [
        ("Held-out questions", summary["questions"]),
        ("Completed queries", summary["completed_queries"]),
        ("Verified references", summary["verified_references"]),
        ("Abstained cases", summary["abstained_cases"]),
        ("Mean retrieval seconds", summary["mean_retrieval_seconds"]),
        ("Mean generation seconds", summary["mean_ask_seconds"])
    ]:
        cards += f"""
        <div class="card">
            <small>{esc(label)}</small>
            <h2>{esc(value)}</h2>
        </div>
        """

    rows = ""

    for item in results:

        rows += f"""
        <tr>
            <td>{esc(item["question_id"])}</td>
            <td>{esc(item["question"])}</td>
            <td>{esc(item.get("status", "error"))}</td>
            <td>{esc(item.get("verified_references", 0))}</td>
            <td>{esc(item.get("ask_seconds", "-"))}</td>
        </tr>
        """

    report = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <title>CiteVeyra AI - Held-out Evaluation</title>
    <style>
    * {{box-sizing:border-box}}
    body {{
        margin:0;padding:40px;
        background:#0b1322;color:#e2e8f0;
        font:15px Arial,sans-serif;
    }}
    main {{max-width:1400px;margin:auto}}
    h1,h2 {{color:#67e8f9}}
    .grid {{
        display:grid;
        grid-template-columns:repeat(auto-fit,minmax(210px,1fr));
        gap:15px;
    }}
    .card {{
        border:1px solid #334155;
        border-radius:12px;
        background:#132238;padding:18px;
    }}
    .notice {{
        padding:16px;margin:20px 0;
        background:#302919;color:#fde68a;
        border-radius:8px;
    }}
    table {{
        width:100%;border-collapse:collapse;
        background:#132238;
    }}
    td,th {{
        text-align:left;padding:14px;
        border-bottom:1px solid #334155;
    }}
    pre {{
        padding:20px;overflow:auto;
        background:#132238;
    }}
    </style>
    </head>
    <body><main>
    <h1>CiteVeyra AI</h1>
    <p>Beyond documents. Grounded in evidence.</p>
    <h2>Held-out RAG Evaluation</h2>
    <p>{esc(summary["status"])}</p>
    <div class="grid">{cards}</div>
    <div class="notice">
        Exact citation integrity does not prove semantic
        correctness. Human correctness and retrieval
        relevance assessments remain pending.
    </div>
    <h2>Individual evaluation results</h2>
    <table>
    <tr>
        <th>ID</th><th>Question</th><th>Status</th>
        <th>Verified references</th><th>Ask seconds</th>
    </tr>
    {rows}
    </table>
    <h2>Execution Summary</h2>
    <pre>{esc(json.dumps(summary, indent=2))}</pre>
    </main></body></html>
    """

    path = run / "evaluation_dashboard.html"
    path.write_text(report, encoding="utf-8")

    return path


def main():

    started = time.perf_counter()

    run = OUTPUT / (
        "run_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    run.mkdir(parents=True, exist_ok=False)

    print("=" * 65)
    print("CITEVEYRA AI")
    print("STEP 61 - HELD-OUT RAG EVALUATION")
    print("=" * 65)

    process = None
    results = []
    errors = []
    tests = {}

    try:

        test_file, original_hash, questions = (
            load_frozen_dataset()
        )

        tests["frozen_dataset_verified"] = True

        print("PASS - Frozen dataset integrity")
        print("PASS - 13 unique held-out questions")
        print("PASS - No development question overlap")

        viewer = CitationPDFViewer()

        tests["original_corpus_counts"] = (
            viewer.original_documents == 15
            and viewer.original_chunks == 10442
        )

        if not tests["original_corpus_counts"]:
            raise RuntimeError("Original corpus count mismatch")

        port = free_port()

        print("Starting local NIST backend...")

        with (run / "backend.log").open(
            "w", encoding="utf-8"
        ) as log:

            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(
                        ROOT / "scripts"
                        / "step47_fastapi_backend.py"
                    ),
                    "--serve",
                    "--port",
                    str(port)
                ],
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT
            )

            wait_for_backend(process, port)

            tests["backend_started"] = True

            spec = request(port, "/openapi.json")

            print("PASS - Backend started")

            for number, question in enumerate(
                questions, start=1
            ):

                qid = question["question_id"]
                query = question["question"]

                print(
                    f"[{number}/{EXPECTED_COUNT}] "
                    f"Evaluating {qid}...",
                    flush=True
                )

                row = {
                    "question_id": qid,
                    "question": query,
                    "reference_requirements": question.get(
                        "requirements", []
                    )
                }

                try:

                    t0 = time.perf_counter()

                    search = request(
                        port,
                        "/search",
                        question_payload(
                            spec, "/search", query
                        )
                    )

                    row["retrieval_seconds"] = round(
                        time.perf_counter() - t0, 4
                    )

                    sources = search["evidence"]

                    if not isinstance(sources, list):
                        raise TypeError(
                            "Invalid search evidence format"
                        )

                    row["sources"] = sources

                    t1 = time.perf_counter()

                    answer = request(
                        port,
                        "/ask",
                        question_payload(
                            spec, "/ask", query
                        )
                    )

                    row["ask_seconds"] = round(
                        time.perf_counter() - t1, 4
                    )

                    row["answer"] = answer
                    row["status"] = answer["status"]

                    model_sources = answer.get(
                        "model_source_chunks", []
                    )

                    if not isinstance(model_sources, list):
                        raise TypeError(
                            "Invalid model source format"
                        )

                    all_sources = sources + model_sources

                    reference_checks = [
                        verify_reference(viewer, source)
                        for source in all_sources
                    ]

                    row["reference_count"] = len(
                        reference_checks
                    )

                    row["verified_references"] = sum(
                        reference_checks
                    )

                    row["citation_integrity_verified"] = (
                        all(reference_checks)
                    )

                    row["automatic_publication_disabled"] = (
                        answer.get(
                            "automatic_factual_answer_publication"
                        ) is False
                    )

                    row["model_called"] = (
                        answer.get("model_called") is True
                    )

                    row["completed"] = True

                    print(
                        f"  Status: {row['status']} | "
                        f"Ask: {row['ask_seconds']} s"
                    )

                except Exception as exc:

                    row["completed"] = False
                    row["status"] = "execution_error"
                    row["error"] = str(exc)

                    errors.append({
                        "question_id": qid,
                        "error": str(exc)
                    })

                    print(f"  ERROR: {exc}")

                results.append(row)

                save_json(
                    run / "evaluation_results.json",
                    results
                )

        tests["frozen_dataset_unchanged"] = (
            sha256(test_file) == original_hash
            and sha256(
                FROZEN / "development.jsonl"
            ) == DEV_HASH
        )

    except Exception as exc:

        errors.append({"error": str(exc)})
        print("ERROR:", exc)

    finally:

        if process is not None:

            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)

        tests["backend_stopped"] = (
            process is None
            or process.poll() is not None
        )

    completed = [
        r for r in results if r.get("completed")
    ]

    reference_count = sum(
        r.get("reference_count", 0)
        for r in completed
    )

    verified_count = sum(
        r.get("verified_references", 0)
        for r in completed
    )

    tests["all_questions_processed"] = (
        len(completed) == EXPECTED_COUNT
    )

    tests["returned_reference_integrity"] = (
        reference_count > 0
        and reference_count == verified_count
    )

    tests["automatic_publication_disabled"] = (
        bool(completed)
        and all(
            r["automatic_publication_disabled"]
            for r in completed
        )
    )

    tests["local_model_exercised"] = any(
        r.get("model_called") for r in completed
    )

    passed = all(tests.values()) and not errors

    def mean(field):
        values = [
            r[field] for r in completed
            if field in r
        ]
        return round(
            sum(values) / len(values), 4
        ) if values else None

    summary = {
        "project": "CiteVeyra AI",
        "step": 61,
        "questions": EXPECTED_COUNT,
        "completed_queries": len(completed),
        "model_called_cases": sum(
            r.get("model_called", False)
            for r in completed
        ),
        "abstained_cases": sum(
            r.get("status") == "abstain"
            for r in completed
        ),
        "review_required_cases": sum(
            r.get("status") == "human_review_required"
            for r in completed
        ),
        "source_references": reference_count,
        "verified_references": verified_count,
        "mean_retrieval_seconds": mean(
            "retrieval_seconds"
        ),
        "mean_ask_seconds": mean("ask_seconds"),
        "controlled_tests": tests,
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests_total": len(tests),
        "model_training_requested": False,
        "private_documents_evaluated": False,
        "independent_semantic_accuracy_evaluated": False,
        "human_review_pending": True,
        "stage_passed": passed,
        "status": (
            "HELDOUT_EVALUATION_EXECUTION_PASSED"
            if passed else "REVIEW_REQUIRED"
        ),
        "errors": errors,
        "processing_seconds": round(
            time.perf_counter() - started, 2
        )
    }

    save_json(
        run / "evaluation_results.json",
        results
    )

    create_review_csv(run, results)

    save_json(
        run / "heldout_evaluation_summary.json",
        summary
    )

    dashboard = create_dashboard(
        run, summary, results
    )

    print(json.dumps(summary, indent=2))
    print(summary["status"])
    print("Outputs saved:", run)

    webbrowser.open(dashboard.as_uri())


if __name__ == "__main__":
    main()
