
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import html
import json
import subprocess
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer

from step27_multi_document_qa import load_corpus

from step47_fastapi_backend import (
    available_port,
    wait_for_server
)

from step48_rest_api_client import (
    CiteVeyraClient,
    APIClientError
)

from step49_streamlit_frontend import (
    wait_for_frontend,
    stop_process
)

from step50_dynamic_pdf_upload import (
    PDFUploadManager,
    UploadRejected,
    create_sample_pdf
)

from step51_dynamic_document_indexing import (
    UploadedDocumentIndex,
    load_uploaded_document,
    sha256_file
)

from step52_dynamic_document_rag import (
    PrivateDocumentRAG,
    latest_index,
    verify_private_source
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "outputs" / "unified_application"
)

UPLOADS = (
    ROOT / "data" / "user_uploads" / "validated"
)

PROJECT = "CiteVeyra AI"
STEP = 53


def timestamp():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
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


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def log_event(run, operation, status):

    event = {
        "operation": operation,
        "status": status,
        "timestamp":
            datetime.now().astimezone().isoformat()
    }

    with open(
        Path(run) / "application_events.jsonl",
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(event) + "\n"
        )


def private_library():

    UPLOADS.mkdir(
        parents=True,
        exist_ok=True
    )

    documents = []

    for directory in sorted(
        UPLOADS.iterdir()
    ):

        if not directory.is_dir():

            continue

        if directory.name.startswith("."):

            continue

        metadata_path = (
            directory / "metadata.json"
        )

        if not metadata_path.is_file():

            continue

        metadata = read_json(
            metadata_path
        )

        documents.append(metadata)

    return documents


def load_private_rag(model):

    directory, manifest = latest_index()

    chunks_path = (
        directory / "user_chunks.jsonl"
    )

    vectors_path = (
        directory / "user_embeddings.npy"
    )

    if (
        sha256_file(chunks_path)
        != manifest["chunk_artifact_sha256"]
        or sha256_file(vectors_path)
        != manifest["vector_artifact_sha256"]
    ):

        raise RuntimeError(
            "Private index integrity failed"
        )

    chunks = [

        json.loads(line)

        for line in chunks_path.read_text(
            encoding="utf-8"
        ).splitlines()

        if line.strip()
    ]

    vectors = np.load(
        vectors_path,
        allow_pickle=False
    )

    if (
        vectors.shape
        != (len(chunks), 384)
        or not np.isfinite(vectors).all()
        or not np.allclose(
            np.linalg.norm(
                vectors,
                axis=1
            ),
            1.0,
            atol=1e-4
        )
    ):

        raise RuntimeError(
            "Invalid private embeddings"
        )

    page_lookup = {}

    for digest in {
        chunk["source_sha256"]
        for chunk in chunks
    }:

        if (
            len(digest) != 64
            or any(
                c not in "0123456789abcdef"
                for c in digest
            )
        ):

            raise RuntimeError(
                "Invalid private document hash"
            )

        metadata, pages, original = (
            load_uploaded_document(
                UPLOADS / digest
            )
        )

        for page in pages:

            page_lookup[
                (
                    metadata["document_id"],
                    page["page_number"]
                )
            ] = {
                "text": page["text"],
                "source_sha256": digest
            }

    for position, chunk in enumerate(
        chunks
    ):

        if chunk["embedding_row"] != position:

            raise RuntimeError(
                "Chunk/vector alignment failed"
            )

        source = {
            **chunk,
            "quote": chunk["text"]
        }

        if not verify_private_source(
            source,
            page_lookup
        ):

            raise RuntimeError(
                "Private source integrity failed"
            )

    index = UploadedDocumentIndex(
        model,
        chunks,
        vectors
    )

    return PrivateDocumentRAG(
        index,
        page_lookup,
        {
            chunk["document_id"]
            for chunk in chunks
        }
    )


def rebuild_private_index():

    command = (
        "import sys, webbrowser; "
        "sys.path.insert(0, 'scripts'); "
        "webbrowser.open = lambda *a, **k: False; "
        "from step51_dynamic_document_indexing import main; "
        "main()"
    )

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            command
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600
    )

    if result.returncode != 0:

        raise RuntimeError(
            "Private document indexing failed"
        )

    if (
        "DYNAMIC_DOCUMENT_INDEXING_IMPLEMENTATION_PASSED"
        not in result.stdout
    ):

        raise RuntimeError(
            "Private index validation not completed"
        )

    directory, manifest = latest_index()

    return manifest


def app_main(backend_port, run):

    import streamlit as st

    run = Path(run)

    config = read_json(
        run / "application_config.json"
    )

    st.set_page_config(
        page_title="CiteVeyra AI",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown(
        """
        <style>

        .stApp {
            background:#091321;
            color:#e2e8f0;
        }

        [data-testid="stSidebar"] {
            background:#111e31;
            border-right:1px solid #334155;
        }

        h1,h2,h3 {
            color:#dbeafe !important;
        }

        [data-testid="stMetric"] {
            background:#14243a;
            border:1px solid #334155;
            border-radius:14px;
            padding:18px;
        }

        [data-testid="stMetricValue"] {
            color:#67e8f9;
        }

        div.stButton > button,
        div.stFormSubmitButton > button {
            background:#0e7490;
            color:white;
            border-radius:9px;
            font-weight:600;
            min-height:42px;
        }

        .brand {
            color:#67e8f9;
            font-size:42px;
            font-weight:800;
            letter-spacing:-1px;
        }

        .tagline {
            color:#94a3b8;
            margin-bottom:20px;
        }

        .evidence-text {
            background:#101f33;
            padding:16px;
            border-left:3px solid #22d3ee;
            border-radius:6px;
            white-space:pre-wrap;
            overflow-wrap:anywhere;
            line-height:1.7;
        }

        </style>

        <div class="brand">
            CiteVeyra AI
        </div>

        <div class="tagline">
            Beyond documents. Grounded in evidence.
        </div>
        """,
        unsafe_allow_html=True
    )

    client = CiteVeyraClient(
        port=backend_port
    )

    try:

        connected = (
            client.health().get("status")
            == "healthy"
        )

    except APIClientError:

        connected = False

    if "unified_session_started" not in st.session_state:

        log_event(
            run,
            "frontend_session",
            "started"
        )

        st.session_state[
            "unified_session_started"
        ] = True

    with st.sidebar:

        st.header("Workspace")

        if connected:

            st.success(
                "NIST backend connected"
            )

        else:

            st.error(
                "Backend unavailable"
            )

        section = st.radio(
            "Navigate",
            [
                "Overview",
                "NIST Knowledge Library",
                "Upload PDF",
                "Private Document Index",
                "Ask Private Documents",
                "System Information"
            ]
        )

        st.divider()

        st.caption(
            "Local application. "
            "Human review required for AI findings."
        )

    def render_text(value):

        safe = html.escape(
            str(value)
        )

        st.markdown(
            f'<div class="evidence-text">'
            f'{safe}</div>',
            unsafe_allow_html=True
        )

    def render_sources(sources):

        if not sources:

            st.info(
                "No permitted sources available."
            )

            return

        for index, source in enumerate(
            sources,
            start=1
        ):

            sid = source.get(
                "source_id",
                source.get(
                    "citation_id",
                    f"S{index}"
                )
            )

            heading = (
                f"{sid} | "
                f"{source.get('document_id')} | "
                f"PDF page {source.get('pdf_page')}"
            )

            with st.expander(
                heading
            ):

                render_text(
                    source.get(
                        "prompt_excerpt",
                        source.get("quote", "")
                    )
                )

                st.caption(
                    f"Chunk: "
                    f"{source.get('chunk_id')}"
                )

                st.json({
                    "document_id":
                        source.get("document_id"),
                    "pdf_page":
                        source.get("pdf_page"),
                    "source_sha256":
                        source.get("source_sha256")
                })

    def api_operation(
        name,
        operation
    ):

        try:

            with st.spinner(
                "Processing request..."
            ):

                result = operation()

            log_event(
                run,
                name,
                "success"
            )

            return result

        except APIClientError as error:

            log_event(
                run,
                name,
                f"http_{error.status_code}"
            )

            st.warning(
                f"Request failed: HTTP "
                f"{error.status_code}"
            )

            return None

    @st.cache_resource
    def embedding_model(path):

        return SentenceTransformer(
            path,
            local_files_only=True
        )

    if section == "Overview":

        st.header(
            "Document Intelligence Platform"
        )

        library = private_library()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "NIST documents",
            config["original_documents"]
        )

        col2.metric(
            "NIST indexed chunks",
            f"{config['original_chunks']:,}"
        )

        col3.metric(
            "Private uploaded PDFs",
            len(library)
        )

        st.subheader("Knowledge Library")

        st.write(
            "Search, summarize and query "
            "the fixed NIST document collection."
        )

        st.subheader("Private Workspace")

        st.write(
            "Upload your own PDFs, build a separate "
            "index and ask document-specific questions."
        )

    elif section == "NIST Knowledge Library":

        st.header("NIST Knowledge Library")

        if not connected:

            st.error(
                "NIST backend unavailable."
            )

            st.stop()

        catalog = api_operation(
            "nist_catalog",
            client.list_documents
        )

        if catalog:

            st.dataframe(
                catalog["documents"],
                use_container_width=True,
                hide_index=True
            )

        mode = st.selectbox(
            "Select operation",
            [
                "Document Search",
                "Ask AI",
                "Document Summary",
                "Source Explorer"
            ]
        )

        if mode in {
            "Document Search",
            "Ask AI"
        }:

            query = st.text_area(
                "Question or search query",
                max_chars=2000
            )

            if st.button("Execute query"):

                if not query.strip():

                    st.warning(
                        "Enter a query."
                    )

                else:

                    method = (
                        client.search
                        if mode == "Document Search"
                        else client.ask
                    )

                    result = api_operation(
                        "nist_search"
                        if mode == "Document Search"
                        else "nist_ask",
                        lambda: method(query)
                    )

                    if result:

                        if mode == "Document Search":

                            render_sources(
                                result.get(
                                    "evidence",
                                    []
                                )
                            )

                        else:

                            st.warning(
                                "Provisional findings. "
                                "Human review required."
                            )

                            findings = result.get(
                                "provisional_findings",
                                []
                            )

                            for finding in findings:

                                render_text(
                                    finding["claim"]
                                )

                            if not findings:

                                st.info(
                                    "No provisional findings."
                                )

                            st.caption(
                                "Model input references, "
                                "not claim-level citations."
                            )

                            st.dataframe(
                                result.get(
                                    "model_source_chunks",
                                    []
                                )
                            )

        elif catalog:

            labels = {

                item["document_id"]:
                    item["title"]

                for item in catalog["documents"]
            }

            document_id = st.selectbox(
                "Select document",
                list(labels),
                format_func=lambda value:
                    f"{value} - {labels[value]}"
            )

            if mode == "Document Summary":

                if st.button("Load summary"):

                    result = api_operation(
                        "nist_summary",
                        lambda:
                            client.summary(document_id)
                    )

                    if result:

                        render_sources(
                            result["citations"]
                        )

            else:

                page = st.number_input(
                    "PDF page",
                    min_value=1,
                    value=1,
                    step=1
                )

                if st.button("Retrieve source page"):

                    result = api_operation(
                        "nist_source_page",
                        lambda: client.source_page(
                            document_id,
                            int(page)
                        )
                    )

                    if result:

                        render_sources(
                            result["passages"]
                        )

    elif section == "Upload PDF":

        st.header("Upload Private PDF")

        st.info(
            "Maximum 10 MB and 100 pages. "
            "Documents remain in separate local storage."
        )

        st.download_button(
            "Download sample test PDF",
            data=(
                run / "unified_sample_upload.pdf"
            ).read_bytes(),
            file_name="unified_sample_upload.pdf",
            mime="application/pdf"
        )

        uploaded = st.file_uploader(
            "Choose a PDF document",
            type=["pdf"]
        )

        if uploaded is not None:

            if st.button("Validate and save PDF"):

                manager = PDFUploadManager(
                    UPLOADS,
                    config["original_hashes"]
                )

                try:

                    record = manager.process(
                        uploaded.name,
                        uploaded.getvalue()
                    )

                    log_event(
                        run,
                        "private_upload",
                        "success"
                    )

                    st.success(
                        "PDF validated and saved."
                    )

                    st.json({
                        "document_id":
                            record["document_id"],
                        "pages":
                            record["page_count"],
                        "native_text_pages":
                            record["native_text_pages"],
                        "status":
                            record["status"]
                    })

                except UploadRejected as error:

                    st.warning(str(error))

                    log_event(
                        run,
                        "private_upload",
                        "rejected"
                    )

        st.subheader(
            "Uploaded documents"
        )

        st.dataframe([

            {
                "document_id":
                    record["document_id"],
                "filename":
                    record["original_filename"],
                "pages":
                    record["page_count"],
                "status":
                    record["status"]
            }

            for record in private_library()

        ])

    elif section == "Private Document Index":

        st.header("Private Document Index")

        try:

            directory, manifest = latest_index()

            col1, col2 = st.columns(2)

            col1.metric(
                "Indexed private documents",
                len(manifest["document_ids"])
            )

            col2.metric(
                "Private chunks",
                manifest["chunks"]
            )

            st.caption(
                f"Index ID: "
                f"{manifest['index_id']}"
            )

        except RuntimeError:

            st.info(
                "No validated private index available."
            )

        st.warning(
            "Rebuilding refreshes the separate private "
            "index. The original NIST index is unchanged."
        )

        if st.button("Build / Refresh Private Index"):

            try:

                with st.spinner(
                    "Generating private document embeddings..."
                ):

                    manifest = rebuild_private_index()

                log_event(
                    run,
                    "private_index_refresh",
                    "success"
                )

                st.success(
                    "Private document index updated."
                )

                st.json({
                    "documents":
                        len(manifest["document_ids"]),
                    "chunks":
                        manifest["chunks"],
                    "embedding_dimension":
                        manifest["embedding_dimension"]
                })

            except Exception:

                st.error(
                    "Private index validation failed."
                )

                log_event(
                    run,
                    "private_index_refresh",
                    "error"
                )

    elif section == "Ask Private Documents":

        st.header("Ask Private Documents")

        try:

            directory, manifest = latest_index()

        except RuntimeError:

            st.warning(
                "Build the private index first."
            )

            st.stop()

        labels = {

            item["document_id"]:
                item["original_filename"]

            for item in private_library()
        }

        document_id = st.selectbox(
            "Select private document",
            manifest["document_ids"],
            format_func=lambda value:
                labels.get(value, value)
        )

        st.caption(
            "Only the selected document is searched."
        )

        mode = st.radio(
            "Operation",
            [
                "Ask AI",
                "Search Evidence"
            ],
            horizontal=True
        )

        query = st.text_area(
            "Enter your question",
            max_chars=2000
        )

        if st.button("Search selected document"):

            st.session_state.pop(
                "private_result",
                None
            )

            if not query.strip():

                st.warning(
                    "Enter a valid question."
                )

            else:

                try:

                    with st.spinner(
                        "Loading and querying private index..."
                    ):

                        if (
                            Path(
                                manifest[
                                    "embedding_model_path"
                                ]
                            ).resolve()
                            != Path(
                                config["embedding_model_path"]
                            ).resolve()
                        ):

                            raise RuntimeError(
                                "Model path mismatch"
                            )

                        model = embedding_model(
                            config["embedding_model_path"]
                        )

                        rag = load_private_rag(
                            model
                        )

                        if mode == "Ask AI":

                            result = rag.ask(
                                f"APP_{timestamp()}",
                                query,
                                document_id
                            )

                            operation = "private_ask"

                        else:

                            sources = rag.index.search(
                                query,
                                document_id=document_id
                            )

                            result = {
                                "question": query,
                                "document_id": document_id,
                                "status": (
                                    "evidence_report"
                                    if sources
                                    else "abstain"
                                ),
                                "sources": sources,
                                "findings": []
                            }

                            operation = "private_search"

                        if result["status"] == (
                            "execution_error"
                        ):

                            raise RuntimeError(
                                "Private generation failed"
                            )

                    if result["status"] in {
                        "human_review_required",
                        "evidence_report",
                        "abstain"
                    }:

                        log_event(
                            run,
                            operation,
                            "success"
                        )

                    st.session_state[
                        "private_result"
                    ] = {
                        "mode": mode,
                        "result": result
                    }

                except Exception:

                    st.error(
                        "Private request could not be completed."
                    )

        saved = st.session_state.get(
            "private_result"
        )

        if (
            saved
            and saved["mode"] == mode
            and saved["result"]["document_id"]
            == document_id
        ):

            result = saved["result"]

            st.subheader(
                "Document response"
            )

            st.caption(
                result["question"]
            )

            st.write(
                "Status:",
                result["status"]
            )

            if result["findings"]:

                st.warning(
                    "Provisional AI findings. "
                    "Human review required."
                )

                for finding in result["findings"]:

                    citations = " ".join(
                        f"[{sid}]"
                        for sid in finding["source_ids"]
                    )

                    render_text(
                        finding["claim"]
                        + " "
                        + citations
                    )

            elif mode == "Ask AI":

                st.info(
                    "No provisional answer available."
                )

            st.subheader(
                "Source evidence"
            )

            render_sources(
                result["sources"]
            )

    elif section == "System Information":

        st.header("System Information")

        st.json({
            "project": PROJECT,
            "frontend": "Streamlit",
            "nist_backend": "FastAPI",
            "private_rag": "Local Python module",
            "backend_connected": connected,
            "private_storage_separate": True,
            "automatic_factual_publication": False,
            "public_network_exposure": False,
            "authentication_implemented": False
        })


def launch():

    started = time.perf_counter()

    print("=" * 60)
    print(PROJECT.upper())
    print("STEP 53 - UNIFIED APPLICATION")
    print("=" * 60)

    run = OUTPUT / f"run_{timestamp()}"

    run.mkdir(
        parents=True,
        exist_ok=False
    )

    rows, vectors, documents, model_path, tracked = (
        load_corpus()
    )

    config = {
        "original_documents":
            len(documents),
        "original_chunks":
            len(rows),
        "original_hashes":
            sorted({
                row["source_sha256"]
                for row in rows
            }),
        "embedding_model_path":
            str(model_path)
    }

    save_json(
        run / "application_config.json",
        config
    )

    sample = create_sample_pdf(
        "CiteVeyra AI test document. "
        "The project supports local PDF search "
        "and document question answering. "
        f"Sample {timestamp()}"
    )

    sample_path = (
        run / "unified_sample_upload.pdf"
    )

    sample_path.write_bytes(sample)

    backend_port = available_port()

    frontend_port = available_port()

    while frontend_port == backend_port:

        frontend_port = available_port()

    backend_address = (
        f"http://127.0.0.1:{backend_port}"
    )

    frontend_address = (
        f"http://127.0.0.1:{frontend_port}"
    )

    backend = None

    frontend = None

    summary = {
        "project": PROJECT,
        "step": STEP,
        "original_documents":
            len(documents),
        "original_indexed_chunks":
            len(rows),
        "backend_started": False,
        "frontend_started": False,
        "private_storage_separate": True,
        "automatic_factual_answer_publication":
            False,
        "authentication_enabled": False,
        "public_network_exposure": False,
        "stage_passed": False
    }

    with open(
        run / "backend.log",
        "w",
        encoding="utf-8"
    ) as backend_log, open(
        run / "frontend.log",
        "w",
        encoding="utf-8"
    ) as frontend_log:

        try:

            backend = subprocess.Popen(
                [
                    sys.executable,
                    str(
                        ROOT / "scripts"
                        / "step47_fastapi_backend.py"
                    ),
                    "--serve",
                    "--port",
                    str(backend_port)
                ],
                cwd=str(ROOT),
                stdout=backend_log,
                stderr=subprocess.STDOUT
            )

            wait_for_server(
                backend,
                backend_address
            )

            catalog = CiteVeyraClient(
                port=backend_port
            ).list_documents()

            if (
                catalog["document_count"] != 15
                or catalog["indexed_chunks"] != 10442
            ):

                raise RuntimeError(
                    "Original corpus mismatch"
                )

            summary["backend_started"] = True

            print("PASS - NIST backend")

            frontend = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(Path(__file__).resolve()),
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    str(frontend_port),
                    "--server.headless",
                    "true",
                    "--server.maxUploadSize",
                    "10",
                    "--browser.gatherUsageStats",
                    "false",
                    "--theme.base",
                    "dark",
                    "--",
                    "--app",
                    "--backend-port",
                    str(backend_port),
                    "--run",
                    str(run)
                ],
                cwd=str(ROOT),
                stdout=frontend_log,
                stderr=subprocess.STDOUT
            )

            wait_for_frontend(
                frontend,
                frontend_address
            )

            summary["frontend_started"] = True

            summary["frontend_url"] = (
                frontend_address
            )

            print(
                "PASS - Unified frontend startup"
            )

            print(
                "\nApplication:",
                frontend_address
            )

            print(
                "Sample PDF:",
                sample_path
            )

            print(
                "Complete browser validation, "
                "then press Ctrl+C."
            )

            webbrowser.open(
                frontend_address
            )

            while True:

                if (
                    backend.poll() is not None
                    or frontend.poll() is not None
                ):

                    raise RuntimeError(
                        "Application process stopped unexpectedly"
                    )

                time.sleep(1)

        except KeyboardInterrupt:

            print(
                "\nStopping CiteVeyra AI..."
            )

        except Exception as error:

            summary["error"] = str(error)

        finally:

            stop_process(frontend)

            stop_process(backend)

            event_path = (
                run / "application_events.jsonl"
            )

            events = []

            if event_path.is_file():

                for line in event_path.read_text(
                    encoding="utf-8"
                ).splitlines():

                    try:

                        events.append(
                            json.loads(line)
                        )

                    except ValueError:

                        continue

            successful = {

                item["operation"]

                for item in events

                if item["status"] == "success"
            }

            required = {
                "nist_search",
                "private_upload",
                "private_index_refresh",
                "private_ask"
            }

            summary[
                "successful_ui_operations"
            ] = sorted(successful)

            summary[
                "required_ui_operations"
            ] = sorted(required)

            summary[
                "required_operations_passed"
            ] = len(
                required.intersection(successful)
            )

            summary[
                "uploaded_private_documents"
            ] = len(
                private_library()
            )

            summary[
                "both_servers_stopped"
            ] = all(
                process is None
                or process.poll() is not None

                for process in [
                    backend,
                    frontend
                ]
            )

            summary["stage_passed"] = (
                summary["backend_started"]
                and summary["frontend_started"]
                and required.issubset(successful)
                and summary["both_servers_stopped"]
                and "error" not in summary
            )

            summary["status"] = (
                "UNIFIED_APPLICATION_IMPLEMENTATION_PASSED"
                if summary["stage_passed"]
                else "REVIEW_REQUIRED"
            )

            summary[
                "independent_semantic_accuracy_evaluated"
            ] = False

            summary[
                "processing_seconds"
            ] = round(
                time.perf_counter() - started,
                2
            )

            save_json(
                run / "unified_application_summary.json",
                summary
            )

            print(
                json.dumps(
                    summary,
                    indent=2
                )
            )

            print(summary["status"])

            print("Outputs saved:", run)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--app",
        action="store_true"
    )

    parser.add_argument(
        "--backend-port",
        type=int,
        default=8765
    )

    parser.add_argument(
        "--run",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if args.app:

        if args.run is None:

            raise ValueError(
                "Run directory required"
            )

        app_main(
            args.backend_port,
            args.run
        )

    else:

        launch()


if __name__ == "__main__":

    main()
