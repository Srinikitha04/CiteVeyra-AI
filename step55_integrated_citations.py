
from __future__ import annotations

import ast
import functools
import inspect
import json
import re
import shutil
import subprocess
import sys
import textwrap
import time
import urllib.request
import webbrowser

from datetime import datetime
from pathlib import Path

import fitz
import streamlit as st

import step53_unified_application as unified

from step54_citation_pdf_viewer import (
    CitationPDFViewer,
    load_viewer,
    render_viewer,
    sha256_file,
    available_port,
    wait_for_frontend,
    stop_process,
    read_jsonl,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "integrated_citations"

PROJECT = "CiteVeyra AI"

CHUNK_PATTERN = re.compile(
    r"^(?:DOC\d+|USR_[0-9a-fA-F]+)"
    r"_P\d+_[FC]\d+$"
)

REQUIRED_OPERATIONS = {

    "nist_reference_opened",
    "private_reference_opened",
    "nist_highlight_rendered",
    "private_highlight_rendered",

}

ACTIVE_RUN = None

BUTTON_COUNTER = 0


def record_event(operation):

    if ACTIVE_RUN is None:

        return

    with open(
        ACTIVE_RUN / "citation_events.jsonl",
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps({
                "operation": operation,
                "time": datetime.now().isoformat(),
            }) + "\n"
        )


def find_citation_ids(value):

    found = []

    def visit(item, depth=0):

        if depth > 8:

            return

        if isinstance(item, dict):

            chunk = item.get("chunk_id")

            if (
                isinstance(chunk, str)
                and CHUNK_PATTERN.fullmatch(chunk)
            ):

                found.append(chunk)

            for child in item.values():

                visit(child, depth + 1)

        elif isinstance(item, (list, tuple)):

            for child in item:

                visit(child, depth + 1)

        elif isinstance(item, str):

            if CHUNK_PATTERN.fullmatch(item):

                found.append(item)

    visit(value)

    return list(dict.fromkeys(found))


def normalize_words(text):

    return re.findall(
        r"\S+",
        text,
    )


def create_highlight(viewer, chunk_id):

    result = viewer.verify_citation(
        chunk_id
    )

    page_data = result["page"]

    path = page_data["path"]

    before_hash = sha256_file(path)

    evidence_words = normalize_words(
        result["source_text"]
    )

    matched_phrase = None

    matched_rectangle = None

    rendered_image = None

    with fitz.open(str(path)) as document:

        page = document.load_page(
            result["pdf_page"] - 1
        )

        words = page.get_text("words")

        lines = {}

        for word in words:

            line_key = (
                word[5],
                word[6],
            )

            lines.setdefault(
                line_key,
                [],
            ).append(word)

        for line_words in lines.values():

            line_words.sort(
                key=lambda item: item[7]
            )

            for phrase_length in range(
                8,
                2,
                -1,
            ):

                if (
                    len(line_words)
                    < phrase_length
                ):

                    continue

                evidence_sequences = {

                    tuple(
                        evidence_words[
                            index:
                            index + phrase_length
                        ]
                    )

                    for index in range(
                        len(evidence_words)
                        - phrase_length + 1
                    )

                }

                for start in range(
                    len(line_words)
                    - phrase_length + 1
                ):

                    selected = line_words[
                        start:
                        start + phrase_length
                    ]

                    phrase_tokens = tuple(
                        item[4]
                        for item in selected
                    )

                    if (
                        phrase_tokens
                        not in evidence_sequences
                    ):

                        continue

                    rectangle = fitz.Rect(
                        selected[0][:4]
                    )

                    for word in selected[1:]:

                        rectangle.include_rect(
                            fitz.Rect(word[:4])
                        )

                    if (
                        rectangle.is_empty
                        or rectangle.is_infinite
                        or not page.rect.contains(
                            rectangle
                        )
                    ):

                        continue

                    matched_phrase = " ".join(
                        phrase_tokens
                    )

                    matched_rectangle = rectangle

                    break

                if matched_phrase:

                    break

            if matched_phrase:

                break

        if matched_rectangle is not None:

            annotation = page.add_highlight_annot(
                matched_rectangle
            )

            annotation.set_colors(
                stroke=(1, 0.85, 0)
            )

            annotation.set_opacity(0.45)

            annotation.update()

            pixmap = page.get_pixmap(

                matrix=fitz.Matrix(
                    1.5,
                    1.5,
                ),

                alpha=False,

                annots=True,

            )

            rendered_image = pixmap.tobytes(
                "png"
            )

    # Highlight is rendered in memory.
    # The original PDF is never saved.

    after_hash = sha256_file(path)

    if before_hash != after_hash:

        raise RuntimeError(
            "Original PDF changed unexpectedly"
        )

    return {

        "chunk_id": chunk_id,

        "document_id": result["document_id"],

        "title": result["title"],

        "pdf_page": result["pdf_page"],

        "scope": page_data["scope"],

        "quote": result["source_text"],

        "highlighted_phrase": matched_phrase,

        "highlight_verified": (
            matched_phrase is not None
            and rendered_image is not None
        ),

        "image": (
            rendered_image
            if rendered_image is not None
            else page_data["image"]
        ),

        "original_pdf_preserved": True,

        "sha256": after_hash,

        "semantic_entailment_verified": False,

        "full_passage_highlighted": False,

    }


def select_reference(chunk_id):

    st.session_state[
        "cv55_selected_chunk"
    ] = chunk_id

    st.session_state[
        "cv55_viewer_mode"
    ] = True


def back_to_workspace():

    st.session_state[
        "cv55_viewer_mode"
    ] = False

    st.session_state.pop(
        "cv55_selected_chunk",
        None,
    )


def render_reference_buttons(
    args,
    kwargs,
):

    global BUTTON_COUNTER

    citations = find_citation_ids(
        [args, kwargs]
    )

    if not citations:

        return

    with st.expander(
        "Open citation in original PDF",
        expanded=False,
    ):

        for citation in citations:

            BUTTON_COUNTER += 1

            st.button(

                f"View source | {citation}",

                key=(
                    f"cv55_source_"
                    f"{BUTTON_COUNTER}_"
                    f"{citation}"
                ),

                on_click=select_reference,

                args=(citation,),

            )


def render_integrated_viewer():

    st.title(
        "Citation & Evidence Viewer"
    )

    st.caption(
        "Beyond documents. Grounded in evidence."
    )

    st.button(

        "Back to main workspace",

        key="cv55_back",

        on_click=back_to_workspace,

    )

    if st.button(
        "Refresh document catalog",
        key="cv55_refresh_catalog",
    ):

        load_viewer.clear()

    citation = st.session_state.get(
        "cv55_selected_chunk"
    )

    if not citation:

        render_viewer()

        return

    try:

        with st.spinner(
            "Verifying citation and rendering PDF..."
        ):

            viewer = load_viewer()

            result = create_highlight(
                viewer,
                citation,
            )

    except Exception as error:

        st.error(str(error))

        return

    scope_prefix = (

        "nist"

        if result["scope"] == "NIST"

        else "private"

    )

    st.success(
        "Original PDF integrity verified"
    )

    st.subheader(
        result["title"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "PDF page",
        result["pdf_page"],
    )

    col2.metric(
        "Collection",
        result["scope"],
    )

    col3.metric(
        "PDF integrity",
        "Verified",
    )

    st.code(
        result["chunk_id"],
        language="text",
    )

    record_event(
        f"{scope_prefix}_reference_opened"
    )

    if result["highlight_verified"]:

        st.success(
            "Exact evidence phrase located "
            "in original PDF."
        )

        st.caption(
            "Matched phrase"
        )

        st.write(
            result["highlighted_phrase"]
        )

        record_event(
            f"{scope_prefix}_highlight_rendered"
        )

    else:

        st.warning(
            "A reliable text highlight could not be "
            "located. Showing the original PDF page "
            "without a highlight."
        )

    st.image(
        result["image"],
        use_container_width=True,
    )

    with st.expander(
        "Complete indexed source passage"
    ):

        st.write(
            result["quote"]
        )

    with st.expander(
        "Citation integrity metadata"
    ):

        st.json({

            "document_id":
                result["document_id"],

            "chunk_id":
                result["chunk_id"],

            "pdf_page":
                result["pdf_page"],

            "sha256":
                result["sha256"],

            "original_pdf_preserved":
                result[
                    "original_pdf_preserved"
                ],

            "highlight_verified":
                result[
                    "highlight_verified"
                ],

            "full_passage_highlighted":
                False,

            "semantic_entailment_verified":
                False,

        })

    st.warning(
        "The highlight identifies a matching evidence "
        "phrase. It does not establish that an entire "
        "AI-generated claim is correct."
    )


def citation_route():

    global BUTTON_COUNTER

    BUTTON_COUNTER = 0

    enabled = st.sidebar.checkbox(

        "Citation & PDF Viewer",

        key="cv55_viewer_mode",

    )

    if enabled:

        render_integrated_viewer()

        return True

    return False


def create_integrated_app():

    if not hasattr(
        unified,
        "_cv55_original_app",
    ):

        unified._cv55_original_app = (
            unified.app_main
        )

    original_app = (
        unified._cv55_original_app
    )

    source = textwrap.dedent(
        inspect.getsource(original_app)
    )

    tree = ast.parse(source)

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

        if not isinstance(
            call,
            ast.Call,
        ):

            continue

        if (

            isinstance(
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
            "Step 53 page configuration not found"
        )

    route_statement = ast.parse(
        "if __cv55_route():\n"
        "    return\n"
    ).body[0]

    function.body.insert(
        insert_position,
        route_statement,
    )

    nested_render = None

    for node in ast.walk(function):

        if (

            isinstance(
                node,
                ast.FunctionDef,
            )

            and node.name
            == "render_sources"

        ):

            nested_render = node

            break

    if nested_render is None:

        raise RuntimeError(
            "Nested citation renderer not found"
        )

    if (

        not nested_render.args.args

        or nested_render.args.args[0].arg
        != "sources"

    ):

        raise RuntimeError(
            "Unexpected citation renderer arguments"
        )

    reference_statement = ast.parse(

        "__cv55_reference_buttons("
        "(sources,), {})"

    ).body[0]

    insertion_index = 0

    if nested_render.body:

        first = nested_render.body[0]

        if (

            isinstance(
                first,
                ast.Expr,
            )

            and isinstance(
                first.value,
                ast.Constant,
            )

            and isinstance(
                first.value.value,
                str,
            )

        ):

            insertion_index = 1

    nested_render.body.insert(

        insertion_index,

        reference_statement,

    )

    function.decorator_list = []

    ast.fix_missing_locations(tree)

    namespace = vars(unified)

    namespace["__cv55_route"] = (
        citation_route
    )

    namespace["__cv55_reference_buttons"] = (
        render_reference_buttons
    )

    exec(

        compile(

            tree,

            "<step55-integrated-app>",

            "exec",

        ),

        namespace,

    )

    return namespace[
        function.name
    ]


def find_previous_application_run():

    folder = (
        ROOT
        / "outputs"
        / "unified_application"
    )

    if not folder.exists():

        raise RuntimeError(
            "Step 53 outputs not found"
        )

    for directory in sorted(
        folder.glob("run_*"),
        reverse=True,
    ):

        for file in directory.glob(
            "*summary.json"
        ):

            try:

                summary = json.loads(
                    file.read_text(
                        encoding="utf-8"
                    )
                )

            except Exception:

                continue

            if (

                summary.get("step") == 53

                and summary.get("stage_passed")
                is True

            ):

                return directory

    raise RuntimeError(
        "No successful Step 53 run found"
    )


def prepare_runtime_config(run):

    previous = (
        find_previous_application_run()
    )

    copied_files = []

    for file in previous.iterdir():

        if not file.is_file():

            continue

        name = file.name.lower()

        is_config = (

            file.suffix.lower() == ".json"

            and "config" in name

        )

        is_sample_pdf = (

            file.suffix.lower() == ".pdf"

            and "sample" in name

        )

        if is_config or is_sample_pdf:

            shutil.copy2(
                file,
                run / file.name,
            )

            copied_files.append(
                file.name
            )

    return copied_files


def run_tests():

    viewer = CitationPDFViewer()

    known_citation = (
        "DOC004_P0010_F0001"
    )

    nist = create_highlight(
        viewer,
        known_citation,
    )

    private_chunks = [

        chunk_id

        for chunk_id, row
        in viewer.chunks.items()

        if viewer.catalog[
            row["document_id"]
        ]["scope"] == "Private"

    ]

    if not private_chunks:

        raise RuntimeError(
            "No indexed private documents"
        )

    private = create_highlight(
        viewer,
        private_chunks[0],
    )

    test_citations = find_citation_ids({

        "sources": [

            {"chunk_id": known_citation},

            {"chunk_id": known_citation},

            {"chunk_id": "FAKE_SOURCE"},

        ]

    })

    rejected = False

    try:

        create_highlight(
            viewer,
            "FAKE_SOURCE",
        )

    except ValueError:

        rejected = True

    app = create_integrated_app()

    return {

        "original_documents_preserved": (
            viewer.original_documents == 15
        ),

        "original_chunks_preserved": (
            viewer.original_chunks == 10442
        ),

        "nist_highlight_verified": (
            nist["highlight_verified"]
        ),

        "private_highlight_verified": (
            private["highlight_verified"]
        ),

        "nist_pdf_preserved": (
            nist["original_pdf_preserved"]
        ),

        "private_pdf_preserved": (
            private["original_pdf_preserved"]
        ),

        "highlight_rendered_png": (
            nist["image"].startswith(
                b"\x89PNG\r\n\x1a\n"
            )
            and private["image"].startswith(
                b"\x89PNG\r\n\x1a\n"
            )
        ),

        "citation_deduplication": (
            test_citations == [
                known_citation
            ]
        ),

        "fabricated_citation_rejected": (
            rejected
        ),

        "unified_app_integration_compiled": (
            callable(app)
        ),

        "semantic_verification_not_claimed": (

            nist[
                "semantic_entailment_verified"
            ] is False

            and private[
                "semantic_entailment_verified"
            ] is False

        ),

    }


def wait_for_backend(process, port):

    deadline = time.monotonic() + 90

    while time.monotonic() < deadline:

        if process.poll() is not None:

            return False

        try:

            with urllib.request.urlopen(

                f"http://127.0.0.1:{port}/health",

                timeout=2,

            ) as response:

                if response.status == 200:

                    return True

        except Exception:

            time.sleep(0.5)

    return False


def app_main(backend_port, run):

    global ACTIVE_RUN

    ACTIVE_RUN = Path(run)

    app = create_integrated_app()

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

    original_script = (
        ROOT
        / "scripts"
        / "step53_unified_application.py"
    )

    original_script_hash = sha256_file(
        original_script
    )

    print("=" * 60)

    print("CITEVEYRA AI")

    print(
        "STEP 55 - INTEGRATED CITATIONS & HIGHLIGHTING"
    )

    print("=" * 60)

    try:

        copied = prepare_runtime_config(
            run
        )

        print(
            "Runtime files prepared:",
            copied,
        )

        tests = run_tests()

        for key, value in tests.items():

            print(

                f"{'PASS' if value else 'FAIL'}"

                f" - {key}"

            )

        if not all(tests.values()):

            raise RuntimeError(
                "Controlled integration tests failed"
            )

        backend_port = available_port()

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
            wait_for_backend(
                backend,
                backend_port,
            )
        )

        if not backend_started:

            raise RuntimeError(
                "NIST backend startup failed"
            )

        print(
            "PASS - NIST backend"
        )

        frontend_port = available_port()

        address = (
            f"http://127.0.0.1:{frontend_port}"
        )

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
                "Integrated frontend startup failed"
            )

        print(
            "PASS - Frontend startup"
        )

        print(
            f"\nApplication: {address}"
        )

        webbrowser.open(
            address
        )

        print(
            "\nPerform NIST and private "
            "citation navigation tests."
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

        errors.append(
            str(error)
        )

        print(
            f"ERROR: {error}"
        )

    finally:

        frontend_stopped = (
            stop_process(frontend)
        )

        backend_stopped = (
            stop_process(backend)
        )

    observed = set()

    event_file = (
        run / "citation_events.jsonl"
    )

    if event_file.exists():

        for event in read_jsonl(
            event_file
        ):

            observed.add(
                event["operation"]
            )

    script_preserved = (

        sha256_file(original_script)

        == original_script_hash

    )

    stage_passed = (

        bool(tests)

        and all(tests.values())

        and backend_started

        and frontend_started

        and REQUIRED_OPERATIONS.issubset(
            observed
        )

        and frontend_stopped

        and backend_stopped

        and script_preserved

        and not errors

    )

    status = (

        "INTEGRATED_CITATION_IMPLEMENTATION_PASSED"

        if stage_passed

        else "REVIEW_REQUIRED"

    )

    summary = {

        "project": PROJECT,

        "step": 55,

        "controlled_tests": tests,

        "controlled_tests_passed":
            sum(bool(v) for v in tests.values()),

        "controlled_tests_total":
            len(tests),

        "backend_started":
            backend_started,

        "frontend_started":
            frontend_started,

        "successful_ui_operations":
            sorted(observed),

        "required_ui_operations":
            sorted(REQUIRED_OPERATIONS),

        "required_operations_passed":
            len(
                observed
                & REQUIRED_OPERATIONS
            ),

        "step53_script_preserved":
            script_preserved,

        "original_pdf_modification_enabled":
            False,

        "highlight_scope":
            "Exact matching phrase only",

        "automatic_factual_answer_publication":
            False,

        "independent_semantic_accuracy_evaluated":
            False,

        "public_network_exposure":
            False,

        "authentication_enabled":
            False,

        "both_servers_stopped":
            frontend_stopped
            and backend_stopped,

        "stage_passed":
            stage_passed,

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

        run / "integrated_citation_summary.json",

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
                sys.argv.index(
                    "--run"
                ) + 1
            ]
        )

        app_main(
            port,
            run,
        )

    else:

        main()
