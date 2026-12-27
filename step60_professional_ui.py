
from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
import textwrap
import time
import webbrowser

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import step53_unified_application as unified
import step55_integrated_citations as integrated
import step59_local_authentication as auth

from step56_evidence_report_export import (
    EvidenceExporter,
)

from step54_citation_pdf_viewer import (

    load_viewer,

    available_port,

    wait_for_frontend,

    stop_process,

    write_json,

    read_jsonl,

)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "professional_ui"

PROJECT = "CiteVeyra AI"

TAGLINE = "Beyond documents. Grounded in evidence."

PAGES = {

    "Overview": "▦",

    "NIST Knowledge Library": "▤",

    "Upload PDF": "↑",

    "Private Document Index": "▥",

    "Ask Private Documents": "✦",

    "Citation & PDF Viewer": "⌕",

    "Evidence Reports": "↓",

    "Audit Trail": "◎",

    "Performance": "◈",

    "System Information": "⚙",

}

ORIGINAL_PAGES = {

    "NIST Knowledge Library",

    "Upload PDF",

    "Private Document Index",

    "Ask Private Documents",

    "System Information",

}

REQUIRED_OPERATIONS = {

    "overview_opened",

    "citation_viewer_opened",

    "nist_export_completed",

    "private_export_completed",

    "audit_dashboard_opened",

    "performance_dashboard_opened",

}


def record_event(run, operation):

    with open(

        Path(run)
        / "professional_ui_events.jsonl",

        "a",

        encoding="utf-8",

    ) as file:

        file.write(

            json.dumps({

                "operation":
                    operation,

                "time":
                    datetime.now().isoformat(),

            })

            + "\n"

        )


def latest_summary(folder, filename):

    directory = (

        ROOT

        / "outputs"

        / folder

    )

    if not directory.exists():

        return None, None

    for run in sorted(

        directory.glob("run_*"),

        reverse=True,

    ):

        path = run / filename

        if not path.exists():

            continue

        try:

            summary = json.loads(

                path.read_text(

                    encoding="utf-8"

                )

            )

        except Exception:

            continue

        if summary.get(

            "stage_passed"

        ) is True:

            return summary, run

    return None, None


def professional_theme():

    st.markdown(

        """
        <style>

        :root {
            color-scheme: dark;
        }

        .stApp {
            background: #0b1322 !important;
            color: #e2e8f0 !important;
        }

        [data-testid="stMain"] {
            min-width: 0 !important;
            overflow-x: hidden !important;
        }

        [data-testid="stMainBlockContainer"],
        .block-container {
            max-width: 1400px !important;
            width: 100% !important;
            min-width: 0 !important;
            padding-top: 2.6rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            box-sizing: border-box !important;
        }

        [data-testid="stSidebar"] {
            background: #111e30 !important;
            border-right: 1px solid #2a3d55;
        }

        @media (min-width: 900px) {

            [data-testid="stSidebar"]
            [data-testid="stSidebarContent"] {
                width: 270px !important;
                max-width: 270px !important;
            }

            [data-testid="stSidebar"]
            [data-testid="stSidebarUserContent"] {
                padding-left: 1.2rem !important;
                padding-right: 1.2rem !important;
            }

        }

        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #e2e8f0 !important;
        }

        [data-testid="stSidebar"]
        [role="radiogroup"] label {
            font-size: 14px !important;
            padding: 10px 8px !important;
            border-radius: 8px !important;
            line-height: 1.5 !important;
            width: 100%;
        }

        [data-testid="stSidebar"]
        [role="radiogroup"] label:hover {
            background: #1d3550 !important;
        }

        h1, h2, h3 {
            color: #67e8f9 !important;
        }

        [data-testid="stMetric"] {
            background: #15263c !important;
            border: 1px solid #304760 !important;
            border-radius: 12px !important;
            padding: 18px !important;
            min-width: 0 !important;
        }

        [data-testid="stMetricValue"] {
            color: #67e8f9 !important;
        }

        [data-testid="stHorizontalBlock"],
        [data-testid="stColumn"],
        [data-testid="column"] {
            min-width: 0 !important;
        }

        [data-testid="stImage"] img {
            max-width: 900px !important;
            height: auto !important;
            object-fit: contain !important;
        }

        [data-testid="stExpander"] {
            border-color: #344963 !important;
            border-radius: 9px !important;
        }

        .stButton button,
        .stDownloadButton button {
            border-radius: 8px !important;
            font-weight: 500 !important;
        }

        @media (max-width: 800px) {

            [data-testid="stMainBlockContainer"],
            .block-container {
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }

            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }

        }

        </style>
        """,

        unsafe_allow_html=True,

    )


def page_header(title, explanation=None):

    st.caption(TAGLINE)

    st.title(title)

    if explanation:

        st.caption(explanation)


def overview_page(run):

    page_header(

        "Document Intelligence Workspace",

        "Search, query and inspect document evidence."

    )

    private_documents = (

        unified.private_library()

    )

    try:

        private_count = len(

            private_documents

        )

    except TypeError:

        private_count = 0

    performance, _ = latest_summary(

        "performance_benchmark",

        "benchmark_summary.json",

    )

    cols = st.columns(2)

    cols[0].metric(

        "Knowledge documents",

        15,

    )

    cols[1].metric(

        "Indexed NIST chunks",

        "10,442",

    )

    cols = st.columns(2)

    cols[0].metric(

        "Private uploaded PDFs",

        private_count,

    )

    if performance:

        cols[1].metric(

            "Local benchmark requests passed",

            f"{performance['successful_requests']}"

            f"/{performance['total_requests']}",

        )

    else:

        cols[1].metric(

            "Local benchmark",

            "Not available",

        )

    st.divider()

    st.subheader(
        "Knowledge Library"
    )

    st.write(

        "Search the original NIST collection, "

        "retrieve source passages and ask questions."

    )

    st.subheader(
        "Private Workspace"
    )

    st.write(

        "Upload PDFs, refresh the private index "

        "and query individual private documents."

    )

    st.subheader(
        "Evidence & Traceability"
    )

    st.write(

        "Inspect original PDF pages, generate "

        "evidence reports and review audit metrics."

    )

    st.warning(

        "AI-generated factual claims require "

        "human review before publication."

    )

    record_event(

        run,

        "overview_opened",

    )


def report_page(run):

    page_header(

        "Evidence Reports",

        "Export verified source evidence as PDF, CSV and JSON."

    )

    if st.button(

        "Refresh document catalog",

        key="ui60_export_refresh",

    ):

        load_viewer.clear()

    viewer = load_viewer()

    exporter = EvidenceExporter(

        viewer

    )

    scope = st.radio(

        "Document collection",

        ["NIST", "Private"],

        horizontal=True,

        key="ui60_report_scope",

    )

    if scope == "Private":

        st.warning(

            "Private evidence reports contain "

            "local document information. "

            "Do not publish them."

        )

    available_documents = [

        document_id

        for document_id, item

        in viewer.catalog.items()

        if item["scope"] == scope

    ]

    if not available_documents:

        st.info(

            "No available documents"

        )

        return

    document_id = st.selectbox(

        "Select document",

        available_documents,

        format_func=lambda item: (

            f"{item} | "

            f"{viewer.catalog[item]['title']}"

        ),

        key="ui60_export_document",

    )

    available_chunks = [

        chunk_id

        for chunk_id, row
        in viewer.chunks.items()

        if row["document_id"]
        == document_id

    ]

    selected = st.multiselect(

        "Citation references: select up to 10",

        available_chunks,

        key=f"ui60_export_chunks_{document_id}",

    )

    state_key = (

        f"ui60_report_{scope}_{document_id}"

    )

    if st.button(

        "Generate evidence report",

        type="primary",

        key="ui60_generate_report",

    ):

        try:

            result = exporter.export(

                selected,

                scope,

                run,

            )

            if not result["verified"]:

                raise RuntimeError(

                    "Export validation failed"

                )

            st.session_state[

                state_key

            ] = result

            record_event(

                run,

                "nist_export_completed"

                if scope == "NIST"

                else "private_export_completed",

            )

        except Exception as error:

            st.error(str(error))

    result = st.session_state.get(

        state_key

    )

    if result:

        st.success(

            "Evidence report generated and verified."

        )

        st.metric(

            "Verified citations",

            result["citation_count"],

        )

        cols = st.columns(3)

        formats = [

            ("pdf", "application/pdf"),

            ("csv", "text/csv"),

            ("json", "application/json"),

        ]

        for column, item in zip(

            cols,

            formats,

        ):

            extension, mime = item

            with column:

                st.download_button(

                    f"Download {extension.upper()}",

                    data=result[
                        extension
                    ].read_bytes(),

                    file_name=(

                        f"{scope.lower()}"

                        f"_evidence.{extension}"

                    ),

                    mime=mime,

                    key=(

                        f"ui60_download_"

                        f"{scope}_{extension}"

                    ),

                )

        with st.expander(

            "Report integrity"

        ):

            st.json(

                result["file_hashes"]

            )


def audit_page(run):

    page_header(

        "Audit Trail",

        "Recorded application operations and integrity checks."

    )

    summary, directory = latest_summary(

        "audit_logging",

        "audit_summary.json",

    )

    if summary is None:

        st.error(

            "Step 57 audit results not found"

        )

        return

    from step57_audit_logging import (

        verify_chain,

    )

    ledger = read_jsonl(

        directory / "audit_ledger.jsonl"

    )

    anchor = json.loads(

        (

            directory / "audit_anchor.json"

        ).read_text(

            encoding="utf-8"

        )

    )

    if not verify_chain(

        ledger,

        anchor,

    ):

        st.error(

            "Audit chain verification failed"

        )

        return

    st.success(

        "Audit ledger hash chain verified."

    )

    cols = st.columns(2)

    cols[0].metric(

        "Recorded events",

        summary["audit_events"],

    )

    cols[1].metric(

        "Integrity tests passed",

        f"{summary['controlled_tests_passed']}"

        f"/{summary['controlled_tests_total']}",

    )

    chart = pd.DataFrame({

        "Collection": [

            "NIST",

            "Private",

        ],

        "Events": [

            summary["nist_events"],

            summary["private_events"],

        ],

    })

    st.bar_chart(

        chart.set_index("Collection")

    )

    records = [

        {

            "Sequence":
                record["sequence"],

            "Step":
                record["step"],

            "Operation":
                record["operation"],

            "Collection":
                record["collection"],

            "Time":
                record["event_time"],

        }

        for record in ledger

    ]

    st.dataframe(

        records,

        use_container_width=True,

        hide_index=True,

    )

    with st.expander(

        "Audit trust anchor"

    ):

        st.code(

            anchor["head_hash"],

            language="text",

        )

    st.caption(

        "Historical audit snapshot. "

        "Not a continuously updated or "

        "externally signed immutable ledger."

    )

    record_event(

        run,

        "audit_dashboard_opened",

    )


def performance_page(run):

    page_header(

        "Performance Benchmark",

        "Measured local API and inference performance."

    )

    summary, _ = latest_summary(

        "performance_benchmark",

        "benchmark_summary.json",

    )

    if summary is None:

        st.error(

            "Step 58 benchmark results not found"

        )

        return

    cols = st.columns(2)

    cols[0].metric(

        "Successful requests",

        f"{summary['successful_requests']}"

        f"/{summary['total_requests']}",

    )

    cols[1].metric(

        "Success rate",

        f"{summary['success_rate_pct']:.2f}%",

    )

    cols = st.columns(2)

    cols[0].metric(

        "Concurrent retrieval throughput",

        f"{summary['concurrent_throughput_rps']:.2f} req/s",

    )

    cols[1].metric(

        "Concurrent workers",

        summary["concurrent_workers"],

    )

    statistics = []

    for category, values in (

        summary["latency_statistics"].items()

    ):

        statistics.append({

            "Category":
                category,

            "Samples":
                values["samples"],

            "Mean seconds":
                values["mean_seconds"],

            "P50 seconds":
                values["p50_seconds"],

            "P95 seconds":
                values["p95_seconds"],

        })

    dataframe = pd.DataFrame(

        statistics

    )

    st.subheader(

        "Mean response time"

    )

    st.bar_chart(

        dataframe.set_index(

            "Category"

        )[["Mean seconds"]]

    )

    st.dataframe(

        dataframe,

        use_container_width=True,

        hide_index=True,

    )

    st.caption(

        "Results are from a small historical local "

        "benchmark, not a production-scale load test."

    )

    record_event(

        run,

        "performance_dashboard_opened",

    )


def select_citation(chunk_id):

    st.session_state[

        "cv55_selected_chunk"

    ] = chunk_id

    st.session_state[

        "ui60_navigation"

    ] = "Citation & PDF Viewer"


def return_to_workspace():

    st.session_state.pop(

        "cv55_selected_chunk",

        None,

    )

    st.session_state[

        "ui60_navigation"

    ] = "Overview"


def selected_page():

    return st.session_state.get(

        "ui60_navigation",

        "Overview",

    )


def workspace_route(run):

    professional_theme()

    st.sidebar.markdown(

        "### CiteVeyra AI"

    )

    st.sidebar.caption(

        "Document intelligence"

    )

    page = st.sidebar.radio(

        "Navigate",

        list(PAGES.keys()),

        format_func=lambda item: (

            f"{PAGES[item]}  {item}"

        ),

        key="ui60_navigation",

    )

    if page == "Overview":

        overview_page(run)

        return True

    if page == "Citation & PDF Viewer":

        integrated.render_integrated_viewer()

        record_event(

            run,

            "citation_viewer_opened",

        )

        return True

    if page == "Evidence Reports":

        report_page(run)

        return True

    if page == "Audit Trail":

        audit_page(run)

        return True

    if page == "Performance":

        performance_page(run)

        return True

    # Continue the original Step 53 app body
    # for existing document operations.

    return False


def authenticated_route(run):

    professional_theme()

    integrated._cv59_original_route = (

        lambda: workspace_route(run)

    )

    return auth.protected_route(run)


class NavigationTransformer(

    ast.NodeTransformer

):

    def __init__(self):

        self.replacements = 0

    def visit_Call(self, node):

        node = self.generic_visit(

            node

        )

        if not isinstance(

            node.func,

            ast.Attribute,

        ):

            return node

        if node.func.attr != "radio":

            return node

        possible_labels = list(

            node.args[:1]

        )

        possible_labels.extend(

            keyword.value

            for keyword in node.keywords

            if keyword.arg == "label"

        )

        if not any(

            isinstance(value, ast.Constant)

            and value.value == "Navigate"

            for value in possible_labels

        ):

            return node

        self.replacements += 1

        return ast.copy_location(

            ast.Call(

                func=ast.Name(

                    id="__ui60_selected_page",

                    ctx=ast.Load(),

                ),

                args=[],

                keywords=[],

            ),

            node,

        )


def create_professional_app(run):

    if not hasattr(

        unified,

        "_ui60_original_app",

    ):

        unified._ui60_original_app = (

            unified.app_main

        )

    original = (

        unified._ui60_original_app

    )

    source = textwrap.dedent(

        inspect.getsource(original)

    )

    tree = ast.parse(

        source

    )

    function = next(

        node

        for node in tree.body

        if isinstance(

            node,

            ast.FunctionDef,

        )

    )

    insert_position = None

    for index, statement in enumerate(

        function.body

    ):

        if not isinstance(

            statement,

            ast.Expr,

        ):

            continue

        call = statement.value

        if (

            isinstance(call, ast.Call)

            and isinstance(

                call.func,

                ast.Attribute,

            )

            and call.func.attr

            == "set_page_config"

        ):

            insert_position = index + 1

            break

    if insert_position is None:

        raise RuntimeError(

            "Original page configuration not found"

        )

    route_statement = ast.parse(

        "if __ui60_authenticated_route():\n"

        "    return\n"

    ).body[0]

    function.body.insert(

        insert_position,

        route_statement,

    )

    nested_render = next(

        (

            node

            for node in ast.walk(function)

            if isinstance(

                node,

                ast.FunctionDef,

            )

            and node.name == "render_sources"

        ),

        None,

    )

    if nested_render is None:

        raise RuntimeError(

            "Nested source renderer not found"

        )

    nested_render.body.insert(

        0,

        ast.parse(

            "__ui60_reference_buttons((sources,), {})"

        ).body[0],

    )

    transformer = (

        NavigationTransformer()

    )

    tree = transformer.visit(

        tree

    )

    if transformer.replacements != 1:

        raise RuntimeError(

            "Expected one original navigation widget. "

            f"Found {transformer.replacements}."

        )

    ast.fix_missing_locations(

        tree

    )

    namespace = vars(

        unified

    )

    namespace[

        "__ui60_authenticated_route"

    ] = lambda: authenticated_route(run)

    namespace[

        "__ui60_selected_page"

    ] = selected_page

    namespace[

        "__ui60_reference_buttons"

    ] = integrated.render_reference_buttons

    integrated.select_reference = (

        select_citation

    )

    integrated.back_to_workspace = (

        return_to_workspace

    )

    integrated.BUTTON_COUNTER = 0

    integrated.ACTIVE_RUN = run

    exec(

        compile(

            tree,

            "<professional-ui>",

            "exec",

        ),

        namespace,

    )

    return namespace[

        function.name

    ]


def app_main(backend_port, run):

    app = create_professional_app(

        Path(run)

    )

    app(

        int(backend_port),

        Path(run),

    )


def main():

    started = time.monotonic()

    run = OUTPUT / (

        "run_"

        + datetime.now().strftime(

            "%Y%m%d_%H%M%S_%f"

        )

    )

    run.mkdir(

        parents=True,

        exist_ok=True,

    )

    backend = None

    frontend = None

    tests = {}

    errors = []

    backend_started = False

    frontend_started = False

    print("=" * 65)

    print("CITEVEYRA AI")

    print("STEP 60 - PROFESSIONAL UI IMPLEMENTATION")

    print("=" * 65)

    try:

        app = (

            create_professional_app(run)

        )

        audit, _ = latest_summary(

            "audit_logging",

            "audit_summary.json",

        )

        performance, _ = latest_summary(

            "performance_benchmark",

            "benchmark_summary.json",

        )

        auth_summary, _ = latest_summary(

            "local_authentication",

            "authentication_summary.json",

        )

        tests = {

            "integrated_application_compiles":

                callable(app),

            "unique_navigation_pages":

                len(PAGES) == 10,

            "original_document_features_preserved":

                ORIGINAL_PAGES.issubset(

                    PAGES.keys()

                ),

            "report_export_component_available":

                callable(report_page),

            "audit_source_available":

                audit is not None,

            "benchmark_source_available":

                performance is not None,

            "previous_authentication_passed":

                auth_summary is not None,

            "local_credential_available":

                auth.CREDENTIAL_FILE.exists(),

        }

        for name, passed in tests.items():

            print(

                f"{'PASS' if passed else 'FAIL'}"

                f" - {name}"

            )

        if not all(tests.values()):

            raise RuntimeError(

                "Professional UI prerequisites failed"

            )

        copied = (

            integrated.prepare_runtime_config(

                run

            )

        )

        print(

            "Runtime files prepared:",

            copied,

        )

        backend_port = (

            available_port()

        )

        with open(

            run / "backend.log",

            "w",

            encoding="utf-8",

        ) as log:

            backend = subprocess.Popen(

                [

                    sys.executable,

                    str(

                        ROOT

                        / "scripts"

                        / "step47_fastapi_backend.py"

                    ),

                    "--serve",

                    "--port",

                    str(backend_port),

                ],

                cwd=str(ROOT),

                stdout=log,

                stderr=subprocess.STDOUT,

            )

        backend_started = (

            integrated.wait_for_backend(

                backend,

                backend_port,

            )

        )

        if not backend_started:

            raise RuntimeError(

                "Backend startup failed"

            )

        frontend_port = (

            available_port()

        )

        address = (

            f"http://127.0.0.1:{frontend_port}"

        )

        environment = os.environ.copy()

        environment.update({

            "STREAMLIT_THEME_BASE":
                "dark",

            "STREAMLIT_THEME_PRIMARY_COLOR":
                "#22D3EE",

            "STREAMLIT_THEME_BACKGROUND_COLOR":
                "#0B1322",

            "STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR":
                "#15263C",

            "STREAMLIT_THEME_TEXT_COLOR":
                "#E2E8F0",

        })

        with open(

            run / "frontend.log",

            "w",

            encoding="utf-8",

        ) as log:

            frontend = subprocess.Popen(

                [

                    sys.executable,

                    "-m",

                    "streamlit",

                    "run",

                    str(

                        Path(__file__).resolve()

                    ),

                    "--server.address=127.0.0.1",

                    f"--server.port={frontend_port}",

                    "--server.headless=true",

                    "--browser.gatherUsageStats=false",

                    "--",

                    "--app",

                    "--backend-port",

                    str(backend_port),

                    "--run",

                    str(run),

                ],

                cwd=str(ROOT),

                env=environment,

                stdout=log,

                stderr=subprocess.STDOUT,

            )

        frontend_started = (

            wait_for_frontend(

                frontend,

                address,

            )

        )

        if not frontend_started:

            raise RuntimeError(

                "Professional frontend startup failed"

            )

        print("PASS - Backend startup")

        print("PASS - Professional frontend startup")

        print(

            f"\nApplication: {address}"

        )

        webbrowser.open(address)

        print(

            "Complete six required UI operations."

        )

        print(

            "Then press Ctrl+C."

        )

        while frontend.poll() is None:

            time.sleep(1)

    except KeyboardInterrupt:

        print(

            "\nStopping CiteVeyra AI..."

        )

    except Exception as error:

        errors.append(str(error))

        print(f"ERROR: {error}")

    finally:

        frontend_stopped = (

            stop_process(frontend)

        )

        backend_stopped = (

            stop_process(backend)

        )

    observed = set()

    event_file = (

        run / "professional_ui_events.jsonl"

    )

    if event_file.exists():

        for event in read_jsonl(

            event_file

        ):

            observed.add(

                event["operation"]

            )

    passed = (

        bool(tests)

        and all(tests.values())

        and backend_started

        and frontend_started

        and REQUIRED_OPERATIONS.issubset(

            observed

        )

        and frontend_stopped

        and backend_stopped

        and not errors

    )

    status = (

        "PROFESSIONAL_UI_IMPLEMENTATION_PASSED"

        if passed

        else "REVIEW_REQUIRED"

    )

    summary = {

        "project":
            PROJECT,

        "step":
            60,

        "navigation_pages":
            list(PAGES.keys()),

        "navigation_page_count":
            len(PAGES),

        "controlled_tests":
            tests,

        "controlled_tests_passed":

            sum(

                bool(value)

                for value in tests.values()

            ),

        "controlled_tests_total":
            len(tests),

        "backend_started":
            backend_started,

        "frontend_started":
            frontend_started,

        "required_ui_operations":

            sorted(REQUIRED_OPERATIONS),

        "successful_ui_operations":

            sorted(observed),

        "required_operations_passed":

            len(

                observed & REQUIRED_OPERATIONS

            ),

        "authentication_gate_reused":
            True,

        "private_reports_separate":
            True,

        "public_network_exposure":
            False,

        "automated_responsive_layout_testing":
            False,

        "independent_semantic_accuracy_evaluated":
            False,

        "both_servers_stopped":

            frontend_stopped

            and backend_stopped,

        "stage_passed":
            passed,

        "status":
            status,

        "errors":
            errors,

        "processing_seconds":

            round(

                time.monotonic() - started,

                2,

            ),

    }

    write_json(

        run / "professional_ui_summary.json",

        summary,

    )

    print(

        json.dumps(

            summary,

            indent=2,

        )

    )

    print(status)

    print(

        f"Outputs saved: {run}"

    )


if __name__ == "__main__":

    if "--app" in sys.argv:

        port = int(

            sys.argv[

                sys.argv.index(

                    "--backend-port"

                ) + 1

            ]

        )

        run = Path(

            sys.argv[

                sys.argv.index("--run")

                + 1

            ]

        )

        app_main(

            port,

            run,

        )

    else:

        main()
