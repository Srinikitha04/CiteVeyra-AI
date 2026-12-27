
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

from step47_fastapi_backend import (
    available_port,
    wait_for_server
)

from step48_rest_api_client import (
    CiteVeyraClient,
    APIClientError
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "streamlit_frontend"

PROJECT = "CiteVeyra AI"
STEP = 49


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


def event_log(run, operation, status):

    event = {
        "timestamp":
            datetime.now().astimezone().isoformat(),
        "operation": operation,
        "status": status
    }

    with open(
        Path(run) / "ui_events.jsonl",
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(event, ensure_ascii=False)
            + "\n"
        )


def app_main(backend_port, run):

    import streamlit as st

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
            background-color: #091321;
            color: #e2e8f0;
        }

        [data-testid="stSidebar"] {
            background-color: #111e31;
            border-right: 1px solid #25364d;
        }

        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }

        h1, h2, h3 {
            color: #dbeafe !important;
        }

        [data-testid="stMetric"] {
            background: #14243a;
            border: 1px solid #2b405c;
            border-radius: 14px;
            padding: 20px;
        }

        [data-testid="stMetricValue"] {
            color: #67e8f9;
        }

        [data-testid="stMetricLabel"] {
            color: #cbd5e1;
        }

        div.stButton > button,
        div.stFormSubmitButton > button {
            background: #0e7490;
            color: white;
            border: 1px solid #0891b2;
            border-radius: 9px;
            font-weight: 600;
            min-height: 44px;
        }

        .brand {
            font-size: 42px;
            font-weight: 800;
            color: #67e8f9;
            letter-spacing: -1px;
        }

        .tagline {
            font-size: 16px;
            color: #94a3b8;
            margin-bottom: 20px;
        }

        .stCaption {
            color: #94a3b8;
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

    if "ui_started" not in st.session_state:

        event_log(
            run,
            "frontend_session",
            "started"
        )

        st.session_state.ui_started = True

    connected = False

    try:

        health = client.health()

        connected = (
            health.get("status") == "healthy"
        )

    except APIClientError:

        connected = False

    with st.sidebar:

        st.header("Workspace")

        if connected:

            st.success("Backend connected")

        else:

            st.error("Backend unavailable")

        section = st.radio(
            "Navigate",
            [
                "Overview",
                "Ask AI",
                "Document Search",
                "Document Library",
                "Document Summaries",
                "Source Explorer",
                "System Information"
            ]
        )

        st.divider()

        st.caption("Local document intelligence")

        st.caption(
            "AI-generated findings remain provisional."
        )

    if not connected:

        st.error(
            "Cannot connect to the local FastAPI backend."
        )

        st.info(
            "Keep the project launcher running in CMD."
        )

        if st.button("Retry connection"):

            st.rerun()

        st.stop()

    def run_operation(name, operation):

        try:

            with st.spinner(
                "Processing request..."
            ):

                response = operation()

            event_log(
                run,
                name,
                "success"
            )

            return response

        except APIClientError as error:

            event_log(
                run,
                name,
                f"http_{error.status_code}"
            )

            if error.status_code == 403:

                st.warning(
                    "Request blocked by security policy."
                )

            elif error.status_code == 404:

                st.warning(
                    "Requested document or page was not found."
                )

            elif error.status_code == 422:

                st.warning(
                    "Check the request and try again."
                )

            elif error.status_code in {
                0, 500, 503
            }:

                st.error(
                    "The backend could not complete the request."
                )

            else:

                st.error(
                    f"API request failed: HTTP "
                    f"{error.status_code}"
                )

            return None

    def get_catalog():

        key = f"catalog_{backend_port}"

        if key not in st.session_state:

            response = run_operation(
                "document_catalog",
                client.list_documents
            )

            if response is not None:

                st.session_state[key] = response

        return st.session_state.get(key)

    def render_evidence(evidence):

        if not evidence:

            st.info(
                "No permitted source passages available."
            )

            return

        for index, source in enumerate(
            evidence,
            start=1
        ):

            citation = source.get(
                "citation_id",
                f"Source {index}"
            )

            title = source.get(
                "title",
                source.get(
                    "document_id",
                    "Source"
                )
            )

            page = source.get(
                "pdf_page",
                "Unknown"
            )

            heading = (
                f"{citation} | {title} "
                f"| PDF page {page}"
            )

            with st.expander(
                heading,
                expanded=index == 1
            ):

                st.text(
                    source.get("quote", "")
                )

                st.caption(
                    f"Document: "
                    f"{source.get('document_id', '')}"
                )

                st.caption(
                    f"Chunk: "
                    f"{source.get('chunk_id', '')}"
                )

                if "cosine_similarity" in source:

                    st.caption(
                        "Cosine similarity: "
                        f"{source['cosine_similarity']:.4f}"
                    )

                if source.get(
                    "exact_source_match"
                ) is True:

                    st.success(
                        "Exact source passage matched"
                    )

                with st.expander(
                    "Source integrity metadata"
                ):

                    st.json({
                        "document_id":
                            source.get("document_id"),

                        "pdf_page":
                            source.get("pdf_page"),

                        "chunk_id":
                            source.get("chunk_id"),

                        "source_sha256":
                            source.get("source_sha256")
                    })

    def document_selector(key):

        catalog = get_catalog()

        if not catalog:

            st.stop()

        documents = catalog["documents"]

        if not documents:

            st.warning(
                "No indexed documents available."
            )

            st.stop()

        labels = {
            item["document_id"]:
                item["title"]
            for item in documents
        }

        document_id = st.selectbox(
            "Select document",
            list(labels),
            format_func=lambda value:
                f"{value} - {labels[value]}",
            key=key
        )

        return document_id

    if section == "Overview":

        st.header("Document Intelligence Workspace")

        catalog = get_catalog()

        if catalog:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Indexed documents",
                catalog["document_count"]
            )

            col2.metric(
                "Indexed chunks",
                f"{catalog['indexed_chunks']:,}"
            )

            col3.metric(
                "Backend",
                "Connected"
            )

            st.subheader("Available documents")

            st.dataframe(
                catalog["documents"],
                use_container_width=True,
                hide_index=True
            )

        st.info(
            "Use the sidebar to ask questions, "
            "search documents, inspect source pages "
            "or retrieve summaries."
        )

    elif section == "Ask AI":

        st.header("Ask your documents")

        st.warning(
            "Generated claims require human review. "
            "Claim-level citation mapping is not "
            "available in this backend version."
        )

        with st.form("ask_form"):

            query = st.text_area(
                "Enter your question",
                placeholder=(
                    "Explain zero trust architecture."
                ),
                max_chars=2000,
                height=130
            )

            submit = st.form_submit_button(
                "Generate answer"
            )

        if submit:

            st.session_state.pop(
                "ask_result",
                None
            )

            if not query.strip():

                st.warning(
                    "Enter a valid question."
                )

            else:

                result = run_operation(
                    "ask_ai",
                    lambda: client.ask(
                        query.strip()
                    )
                )

                if result is not None:

                    st.session_state.ask_result = result

        result = st.session_state.get(
            "ask_result"
        )

        if result:

            st.subheader(
                "Provisional findings"
            )

            st.caption(
                result.get("query", "")
            )

            findings = result.get(
                "provisional_findings",
                []
            )

            if findings:

                for index, finding in enumerate(
                    findings,
                    start=1
                ):

                    st.text(
                        f"{index}. "
                        f"{finding.get('claim', '')}"
                    )

                st.warning(
                    "Human review required before "
                    "factual publication."
                )

            else:

                st.info(
                    "Insufficient supported findings."
                )

            st.subheader(
                "Model input source references"
            )

            st.caption(
                "These are source chunks provided to "
                "the model, not verified claim citations."
            )

            sources = result.get(
                "model_source_chunks",
                []
            )

            if sources:

                st.dataframe(
                    sources,
                    use_container_width=True,
                    hide_index=True
                )

    elif section == "Document Search":

        st.header("Search document evidence")

        with st.form("search_form"):

            query = st.text_input(
                "Search query",
                placeholder=(
                    "secure software development practices"
                ),
                max_chars=2000
            )

            submit = st.form_submit_button(
                "Search documents"
            )

        if submit:

            st.session_state.pop(
                "search_result",
                None
            )

            if not query.strip():

                st.warning(
                    "Enter a valid search query."
                )

            else:

                result = run_operation(
                    "document_search",
                    lambda: client.search(
                        query.strip()
                    )
                )

                if result is not None:

                    st.session_state.search_result = result

        result = st.session_state.get(
            "search_result"
        )

        if result:

            evidence = result.get(
                "evidence",
                []
            )

            st.subheader(
                f"Retrieved sources ({len(evidence)})"
            )

            st.caption(
                result.get("query", "")
            )

            st.caption(
                "Exact source matching does not "
                "establish semantic relevance."
            )

            render_evidence(evidence)

    elif section == "Document Library":

        st.header("Document Library")

        catalog = get_catalog()

        if catalog:

            keyword = st.text_input(
                "Filter by document title"
            )

            documents = [
                document
                for document in catalog["documents"]
                if keyword.lower()
                in document["title"].lower()
            ]

            st.caption(
                f"{len(documents)} documents"
            )

            st.dataframe(
                documents,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Export document catalog",
                data=json.dumps(
                    documents,
                    indent=2
                ),
                file_name="document_catalog.json",
                mime="application/json"
            )

    elif section == "Document Summaries":

        st.header("Document Summaries")

        document_id = document_selector(
            "summary_document"
        )

        if st.button("Load summary"):

            st.session_state.pop(
                "summary_result",
                None
            )

            response = run_operation(
                "document_summary",
                lambda: client.summary(
                    document_id
                )
            )

            if response is not None:

                st.session_state.summary_result = (
                    response
                )

        result = st.session_state.get(
            "summary_result"
        )

        if (
            result
            and result.get("document_id")
            == document_id
        ):

            st.subheader(
                result.get("title", document_id)
            )

            st.metric(
                "Verified extractive references",
                result.get(
                    "verified_citations",
                    0
                )
            )

            st.caption(
                "This is an extractive summary. "
                "Independent summary quality "
                "has not been evaluated."
            )

            render_evidence(
                result.get("citations", [])
            )

    elif section == "Source Explorer":

        st.header("Source Explorer")

        document_id = document_selector(
            "source_document"
        )

        page = st.number_input(
            "PDF page number",
            min_value=1,
            value=1,
            step=1
        )

        if st.button("Retrieve PDF page"):

            st.session_state.pop(
                "page_result",
                None
            )

            result = run_operation(
                "source_page",
                lambda: client.source_page(
                    document_id,
                    int(page)
                )
            )

            if result is not None:

                st.session_state.page_result = result

        result = st.session_state.get(
            "page_result"
        )

        if (
            result
            and result.get("document_id")
            == document_id
            and result.get("pdf_page")
            == int(page)
        ):

            st.subheader(
                f"{document_id} | PDF page {page}"
            )

            render_evidence(
                result.get("passages", [])
            )

    elif section == "System Information":

        st.header("System Information")

        st.json({
            "project": PROJECT,
            "frontend": "Streamlit",
            "backend": "FastAPI",
            "client": "Python REST client",
            "transport": "Local HTTP",
            "backend_connected": connected,
            "read_only_document_access": True,
            "automatic_factual_publication": False,
            "claim_level_citation_mapping": False,
            "authentication_implemented": False
        })

        if st.button("Inspect API schema"):

            schema = run_operation(
                "api_schema",
                client.openapi
            )

            if schema:

                st.json(
                    list(
                        schema.get(
                            "paths",
                            {}
                        )
                    )
                )


def wait_for_frontend(
    process,
    address,
    timeout=90
):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if process.poll() is not None:

            raise RuntimeError(
                "Streamlit terminated before startup"
            )

        try:

            with urlopen(
                address + "/_stcore/health",
                timeout=2
            ) as response:

                if response.status == 200:

                    return

        except Exception:

            pass

        time.sleep(0.5)

    raise RuntimeError(
        "Frontend startup timed out"
    )


def stop_process(process):

    if process is None:
        return

    if process.poll() is None:

        process.terminate()

        try:

            process.wait(timeout=15)

        except subprocess.TimeoutExpired:

            process.kill()

            process.wait(timeout=15)


def launch():

    started = time.perf_counter()

    print("=" * 60)
    print(PROJECT.upper())
    print("STEP 49 - STREAMLIT FRONTEND")
    print("=" * 60)

    run = OUTPUT / f"run_{timestamp()}"

    run.mkdir(
        parents=True,
        exist_ok=False
    )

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
        "frontend": "Streamlit",
        "backend": "FastAPI",
        "rest_client_reused": True,
        "backend_startup_verified": False,
        "frontend_http_health_verified": False,
        "document_catalog_verified": False,
        "browser_interaction_tests_completed": False,
        "document_upload_enabled": False,
        "authentication_enabled": False,
        "public_network_exposure": False,
        "automatic_factual_publication": False,
        "stage_passed": False,
        "status": "STARTUP_PENDING"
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

            summary[
                "backend_startup_verified"
            ] = True

            print("PASS - Backend server startup")

            client = CiteVeyraClient(
                port=backend_port
            )

            catalog = client.list_documents()

            summary["documents"] = (
                catalog["document_count"]
            )

            summary["indexed_chunks"] = (
                catalog["indexed_chunks"]
            )

            summary[
                "document_catalog_verified"
            ] = (
                catalog["document_count"] == 15
                and catalog["indexed_chunks"] == 10442
            )

            if not summary[
                "document_catalog_verified"
            ]:

                raise RuntimeError(
                    "Corpus catalog mismatch"
                )

            print("PASS - Document catalog")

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
                    "--browser.gatherUsageStats",
                    "false",
                    "--theme.base",
                    "dark",
                    "--theme.primaryColor",
                    "#22d3ee",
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

            summary[
                "frontend_http_health_verified"
            ] = True

            summary["frontend_url"] = (
                frontend_address
            )

            summary["backend_url"] = (
                backend_address
            )

            summary["status"] = (
                "STREAMLIT_FRONTEND_STARTUP_PASSED"
            )

            summary["startup_tests_passed"] = 3

            summary["startup_seconds"] = round(
                time.perf_counter() - started,
                2
            )

            save_json(
                run / "frontend_summary.json",
                summary
            )

            print("PASS - Streamlit HTTP health")

            print(
                json.dumps(
                    summary,
                    indent=2
                )
            )

            print("\nApplication:", frontend_address)

            print("Outputs:", run)

            print(
                "\nSTREAMLIT_FRONTEND_STARTUP_PASSED"
            )

            print(
                "\nKeep this CMD window open."
            )

            print(
                "Press Ctrl+C to stop both servers."
            )

            webbrowser.open(frontend_address)

            while True:

                if (
                    frontend.poll() is not None
                    or backend.poll() is not None
                ):

                    raise RuntimeError(
                        "An application process stopped"
                    )

                time.sleep(1)

        except KeyboardInterrupt:

            print(
                "\nStopping CiteVeyra AI..."
            )

        except Exception as error:

            summary["status"] = "REVIEW_REQUIRED"

            summary["error"] = str(error)

            save_json(
                run / "frontend_summary.json",
                summary
            )

            print("ERROR:", error)

            print("Check logs:", run)

        finally:

            stop_process(frontend)
            stop_process(backend)

            event_path = run / "ui_events.jsonl"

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

            successful_operations = {
                item.get("operation")
                for item in events
                if item.get("status") == "success"
            }

            required_operations = {
                "document_catalog",
                "document_search",
                "ask_ai",
                "document_summary",
                "source_page"
            }

            session_started = any(
                item.get("operation")
                == "frontend_session"
                for item in events
            )

            workflow_verified = (
                session_started
                and required_operations.issubset(
                    successful_operations
                )
            )

            summary[
                "frontend_session_started"
            ] = session_started

            summary[
                "ui_api_operations_observed"
            ] = sorted(
                successful_operations
            )

            summary[
                "required_ui_api_operations"
            ] = sorted(
                required_operations
            )

            summary[
                "browser_interaction_tests_completed"
            ] = workflow_verified

            summary["both_servers_stopped"] = all(
                process is None
                or process.poll() is not None
                for process in [
                    backend,
                    frontend
                ]
            )

            summary["stage_passed"] = (
                workflow_verified
                and summary[
                    "backend_startup_verified"
                ]
                and summary[
                    "frontend_http_health_verified"
                ]
                and summary[
                    "document_catalog_verified"
                ]
                and summary[
                    "both_servers_stopped"
                ]
                and "error" not in summary
            )

            if summary["stage_passed"]:

                summary["status"] = (
                    "STREAMLIT_FRONTEND_IMPLEMENTATION_PASSED"
                )

            elif "error" not in summary:

                summary["status"] = (
                    "FRONTEND_INTERACTION_REVIEW_PENDING"
                )

            save_json(
                run / "frontend_summary.json",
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
                "Frontend run directory required"
            )

        app_main(
            args.backend_port,
            args.run
        )

    else:

        launch()


if __name__ == "__main__":

    main()
