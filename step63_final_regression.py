
import hashlib
import html
import json
import secrets
import subprocess
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer

import step50_dynamic_pdf_upload as upload
import step51_dynamic_document_indexing as indexing
import step52_dynamic_document_rag as rag
import step59_local_authentication as auth

from step54_citation_pdf_viewer import CitationPDFViewer
from step56_evidence_report_export import EvidenceExporter

from step61_heldout_evaluation import (
    free_port,
    request,
    wait_for_backend,
    question_payload,
    verify_reference
)


ROOT = Path(__file__).resolve().parents[1]

RUN = (
    ROOT / "outputs" / "final_regression"
    / (
        "run_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )
)

RUN.mkdir(parents=True, exist_ok=False)

TESTS = {}
ERRORS = []


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def read_jsonl(path):

    return [
        json.loads(line)
        for line in Path(path).read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]


def check(name, function):

    try:

        result = function()

        TESTS[name] = bool(result)

        print(
            ("PASS" if result else "FAIL"),
            "-", name,
            flush=True
        )

    except Exception as exc:

        TESTS[name] = False

        ERRORS.append({
            "test": name,
            "error": str(exc)
        })

        print(
            "FAIL -", name, "-", exc,
            flush=True
        )


def latest_passed_summary(folder, filename):

    paths = sorted(
        (ROOT / "outputs" / folder).glob(
            f"run_*/{filename}"
        ),
        reverse=True
    )

    for path in paths:

        value = read_json(path)

        if value.get("stage_passed") is True:
            return path, value

    raise RuntimeError(
        f"No passed summary found: {folder}"
    )


def corpus_snapshot(viewer):

    return {
        document_id: sha256(
            document["path"]
        )
        for document_id, document
        in viewer.catalog.items()
    }


def historical_ui_test():

    path, summary = latest_passed_summary(
        "professional_ui",
        "professional_ui_summary.json"
    )

    required = {
        "overview_opened",
        "citation_viewer_opened",
        "nist_export_completed",
        "private_export_completed",
        "audit_dashboard_opened",
        "performance_dashboard_opened"
    }

    return (
        summary.get("stage_passed") is True
        and required.issubset(
            set(
                summary.get(
                    "successful_ui_operations", []
                )
            )
        )
    )


def synthetic_upload_test():

    storage = RUN / "synthetic_upload"

    storage.mkdir(exist_ok=True)

    content = upload.create_sample_pdf(
        "CiteVeyra regression test. "
        "This is synthetic document evidence."
    )

    manager = upload.PDFUploadManager(
        storage, set()
    )

    manager.process(
        "regression_sample.pdf",
        content
    )

    originals = list(
        storage.rglob("original.pdf")
    )

    if len(originals) != 1:
        raise RuntimeError(
            "Synthetic PDF was not stored exactly once"
        )

    original = originals[0]

    if original.read_bytes() != content:
        raise RuntimeError(
            "Uploaded PDF bytes changed"
        )

    metadata, pages, original_path = (
        indexing.load_uploaded_document(
            original.parent
        )
    )

    valid = (
        metadata["page_count"] == 1
        and bool(pages)
        and Path(original_path).read_bytes()
        == content
    )

    try:

        manager.process(
            "invalid.txt",
            b"Not a PDF document"
        )

    except Exception:
        pass

    invalid_blocked = (
        len(
            list(storage.rglob("original.pdf"))
        ) == 1
    )

    return valid, invalid_blocked


def private_retrieval_test(viewer):

    directory, manifest = rag.latest_index()

    directory = Path(directory)

    chunks = read_jsonl(
        directory / "user_chunks.jsonl"
    )

    vectors = np.load(
        directory / "user_embeddings.npy",
        allow_pickle=False
    )

    if vectors.shape != (len(chunks), 384):
        raise RuntimeError(
            "Private embedding dimensions changed"
        )

    document_ids = list(
        manifest["document_ids"]
    )

    if not document_ids:
        raise RuntimeError(
            "Private index is empty"
        )

    # Prefer the non-personal sample test document.
    sample_ids = [
        doc_id
        for doc_id in document_ids
        if "sample" in str(
            viewer.catalog.get(
                doc_id, {}
            ).get("title", "")
        ).lower()
    ]

    selected = (
        sample_ids[0]
        if sample_ids
        else document_ids[0]
    )

    model = SentenceTransformer(
        str(
            manifest["embedding_model_path"]
        ),
        local_files_only=True
    )

    index = indexing.UploadedDocumentIndex(
        model,
        chunks,
        vectors
    )

    sources = index.search(
        "Document information and summary",
        top_k=3,
        document_id=selected
    )

    if not sources:
        return False, False

    isolated = all(
        source["document_id"] == selected
        and source["document_id"].startswith("USR_")
        for source in sources
    )

    verified = True

    for source in sources:

        citation = viewer.verify_citation(
            source["chunk_id"]
        )

        verified = verified and (
            citation.get(
                "pdf_integrity_verified"
            ) is True
            and citation.get(
                "private_offsets_verified"
            ) is True
            and citation["document_id"] == selected
        )

    # Private source text is not exported here.
    return isolated, verified


def synthetic_auth_test():

    password = secrets.token_urlsafe(24)

    credential = auth.create_credential(
        password
    )

    return (
        auth.verify_password(
            password,
            credential
        )
        and not auth.verify_password(
            password + "_wrong",
            credential
        )
    )


def create_dashboard(summary):

    rows = ""

    for name, passed in TESTS.items():

        color = (
            "#4ade80" if passed
            else "#f87171"
        )

        rows += (
            f"<tr><td>{html.escape(name)}</td>"
            f"<td style='color:{color}'>"
            f"{'PASS' if passed else 'FAIL'}"
            f"</td></tr>"
        )

    report = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <title>CiteVeyra AI - Regression</title>
    <style>
    body {{
        background:#0b1322;
        color:#e2e8f0;
        font:15px Arial,sans-serif;
        padding:40px;
    }}

    main {{
        max-width:1250px;
        margin:auto;
    }}

    h1,h2 {{color:#67e8f9}}

    .grid {{
        display:grid;
        grid-template-columns:repeat(3,1fr);
        gap:16px;
    }}

    .card {{
        background:#132238;
        border:1px solid #334155;
        padding:20px;
        border-radius:12px;
    }}

    table {{
        width:100%;
        border-collapse:collapse;
        background:#132238;
    }}

    th,td {{
        padding:14px;
        text-align:left;
        border-bottom:1px solid #334155;
    }}

    .notice {{
        background:#302919;
        color:#fde68a;
        padding:18px;
        margin-top:20px;
        border-radius:8px;
    }}
    </style>
    </head>

    <body>
    <main>
    <h1>CiteVeyra AI</h1>
    <p>Beyond documents. Grounded in evidence.</p>

    <h2>Final Regression Testing</h2>

    <p>{summary["status"]}</p>

    <div class="grid">
        <div class="card">
            Tests passed
            <h2>{summary["tests_passed"]}</h2>
        </div>
        <div class="card">
            Total tests
            <h2>{summary["tests_total"]}</h2>
        </div>
        <div class="card">
            Execution seconds
            <h2>{summary["processing_seconds"]}</h2>
        </div>
    </div>

    <h2>Regression results</h2>

    <table>
    <tr><th>Test</th><th>Result</th></tr>
    {rows}
    </table>

    <div class="notice">
    Regression checks validate implementation behavior.
    They do not establish production security,
    independent answer accuracy or new browser testing.
    </div>

    </main>
    </body>
    </html>
    """

    path = RUN / "regression_dashboard.html"

    path.write_text(
        report,
        encoding="utf-8"
    )

    return path


def main():

    start = time.perf_counter()

    process = None
    viewer = None

    before = {}
    protected_hashes = {}

    print("=" * 65)
    print("CITEVEYRA AI")
    print("STEP 63 - FINAL REGRESSION TESTING")
    print("=" * 65)

    try:

        viewer = CitationPDFViewer()

        before = corpus_snapshot(viewer)

        evaluation = (
            ROOT / "outputs"
            / "heldout_evaluation"
            / "run_20261227_151938_924831"
        )

        review = (
            ROOT / "outputs"
            / "human_evaluation"
            / "run_20261227_151938_924831"
        )

        review_summary = (
            review
            / "human_evaluation_summary.json"
        )

        protected_files = [
            evaluation / "evaluation_results.json",
            evaluation / "heldout_evaluation_summary.json",
            review / "human_reviews.json",
            review_summary,
            ROOT / "data" / "local_auth"
            / "credential.json"
        ]

        protected_hashes = {
            path: sha256(path)
            for path in protected_files
        }

        check(
            "original_documents_preserved",
            lambda: viewer.original_documents == 15
        )

        check(
            "original_chunks_preserved",
            lambda: viewer.original_chunks == 10442
        )

        check(
            "historical_ui_validation_verified",
            historical_ui_test
        )

        check(
            "human_review_completed",
            lambda: (
                read_json(review_summary).get(
                    "stage_passed"
                ) is True
                and read_json(review_summary).get(
                    "human_reviewed_questions"
                ) == 13
            )
        )

        check(
            "synthetic_password_verification",
            synthetic_auth_test
        )

        try:

            valid, blocked = synthetic_upload_test()

            check(
                "synthetic_pdf_upload",
                lambda: valid
            )

            check(
                "invalid_upload_not_stored",
                lambda: blocked
            )

        except Exception as exc:

            TESTS["synthetic_pdf_upload"] = False
            TESTS["invalid_upload_not_stored"] = False

            ERRORS.append({
                "test": "synthetic_upload",
                "error": str(exc)
            })

        try:

            isolated, verified = (
                private_retrieval_test(viewer)
            )

            check(
                "private_retrieval_isolation",
                lambda: isolated
            )

            check(
                "private_source_integrity",
                lambda: verified
            )

        except Exception as exc:

            TESTS["private_retrieval_isolation"] = False
            TESTS["private_source_integrity"] = False

            ERRORS.append({
                "test": "private_retrieval",
                "error": str(exc)
            })

        port = free_port()

        print("Starting local backend...")

        with (RUN / "backend.log").open(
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

            check(
                "live_backend_health",
                lambda: bool(
                    request(port, "/health")
                )
            )

            spec = request(
                port, "/openapi.json"
            )

            # Previously exercised benchmark query,
            # not a held-out evaluation question.
            query = (
                "Explain secure software "
                "development practices."
            )

            search = request(
                port,
                "/search",
                question_payload(
                    spec, "/search", query
                )
            )

            sources = search["evidence"]

            check(
                "live_nist_retrieval",
                lambda: (
                    bool(sources)
                    and all(
                        s["document_id"].startswith(
                            "DOC"
                        )
                        for s in sources
                    )
                )
            )

            check(
                "nist_retrieval_citation_integrity",
                lambda: (
                    bool(sources)
                    and all(
                        verify_reference(
                            viewer, source
                        )
                        for source in sources
                    )
                )
            )

            answer = request(
                port,
                "/ask",
                question_payload(
                    spec, "/ask", query
                )
            )

            check(
                "local_llm_generation",
                lambda: answer.get(
                    "model_called"
                ) is True
            )

            check(
                "automatic_publication_disabled",
                lambda: answer.get(
                    "automatic_factual_answer_publication"
                ) is False
            )

            model_sources = answer.get(
                "model_source_chunks", []
            )

            check(
                "model_reference_integrity",
                lambda: (
                    bool(model_sources)
                    and all(
                        verify_reference(
                            viewer, source
                        )
                        for source in model_sources
                    )
                )
            )

            if not sources:

                raise RuntimeError(
                    "No NIST evidence available for export"
                )

            chunk_id = sources[0]["chunk_id"]

            def export_test():

                exporter = EvidenceExporter(
                    viewer
                )

                result = exporter.export(
                    [chunk_id],
                    "NIST",
                    RUN
                )

                return (
                    result.get("verified") is True
                    and all(
                        Path(result[key]).is_file()
                        for key in ("pdf", "csv", "json")
                    )
                )

            check(
                "nist_evidence_export",
                export_test
            )

    except Exception as exc:

        ERRORS.append({
            "test": "regression_execution",
            "error": str(exc)
        })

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

        check(
            "backend_clean_shutdown",
            lambda: (
                process is None
                or process.poll() is not None
            )
        )

        check(
            "original_pdf_bytes_preserved",
            lambda: (
                bool(before)
                and viewer is not None
                and corpus_snapshot(viewer)
                == before
            )
        )

        check(
            "credentials_and_evaluation_preserved",
            lambda: (
                bool(protected_hashes)
                and all(
                    sha256(path) == digest
                    for path, digest
                    in protected_hashes.items()
                )
            )
        )

    expected_tests = 19

    passed = (
        len(TESTS) == expected_tests
        and all(TESTS.values())
        and not ERRORS
    )

    summary = {
        "project": "CiteVeyra AI",
        "step": 63,
        "controlled_tests": TESTS,
        "tests_passed": sum(TESTS.values()),
        "tests_total": len(TESTS),
        "expected_tests": expected_tests,
        "fresh_browser_integration_tested": False,
        "production_security_certified": False,
        "heldout_questions_reused": 0,
        "private_text_exported": False,
        "model_training_requested": False,
        "stage_passed": passed,
        "status": (
            "FINAL_REGRESSION_IMPLEMENTATION_PASSED"
            if passed else "REVIEW_REQUIRED"
        ),
        "errors": ERRORS,
        "processing_seconds": round(
            time.perf_counter() - start, 2
        )
    }

    (
        RUN / "final_regression_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    dashboard = create_dashboard(summary)

    print(json.dumps(summary, indent=2))
    print(summary["status"])
    print("Outputs saved:", RUN)

    webbrowser.open(dashboard.as_uri())


if __name__ == "__main__":
    main()
