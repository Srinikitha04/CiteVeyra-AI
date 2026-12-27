
from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

from datetime import datetime
from pathlib import Path

import fitz
import streamlit as st

from step27_multi_document_qa import (
    load_corpus,
    load_documents,
)

from step51_dynamic_document_indexing import (
    load_uploaded_document,
)

from step52_dynamic_document_rag import (
    latest_index,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "citation_pdf_viewer"

PRIVATE_STORAGE = (
    ROOT / "data" / "user_uploads" / "validated"
)

PROJECT = "CiteVeyra AI"

TAGLINE = "Beyond documents. Grounded in evidence."


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def read_jsonl(path):

    with open(path, encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def write_json(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def normalized(text):

    return " ".join(text.split())


def page_number(row):

    return int(
        row.get(
            "pdf_page",
            row.get("page_number", 0),
        )
    )


def source_text(row):

    return row.get(
        "text",
        row.get("quote", ""),
    )


class CitationPDFViewer:

    def __init__(self):

        rows, vectors, document_rows, model_path, tracked = (
            load_corpus()
        )

        self.catalog = {}
        self.chunks = {}
        self.private_pages = {}

        documents = load_documents()

        for document_id, document in documents.items():

            self.catalog[document_id] = {
                "document_id": document_id,
                "title": document.get(
                    "title",
                    document_id,
                ),
                "path": Path(document["path"]),
                "sha256": document["sha256"],
                "page_count": int(
                    document["page_count"]
                ),
                "scope": "NIST",
            }

        for row in rows:

            document_id = row["document_id"]

            if document_id not in self.catalog:

                raise ValueError(
                    "Unknown original document"
                )

            self.chunks[row["chunk_id"]] = row

            if row.get("title"):

                self.catalog[document_id]["title"] = (
                    row["title"]
                )

        self.original_documents = len(self.catalog)
        self.original_chunks = len(self.chunks)

        self.load_private_documents()

    def load_private_documents(self):

        if not PRIVATE_STORAGE.exists():

            return

        for directory in sorted(
            PRIVATE_STORAGE.iterdir()
        ):

            if not directory.is_dir():

                continue

            if not (
                directory / "metadata.json"
            ).exists():

                continue

            metadata, pages, pdf_path = (
                load_uploaded_document(directory)
            )

            document_id = metadata["document_id"]

            self.catalog[document_id] = {
                "document_id": document_id,
                "title": metadata["original_filename"],
                "path": Path(pdf_path),
                "sha256": metadata["sha256"],
                "page_count": int(
                    metadata["page_count"]
                ),
                "scope": "Private",
            }

            if isinstance(pages, dict):

                pages = pages.values()

            for page in pages:

                number = int(
                    page.get(
                        "page_number",
                        page.get("pdf_page", 0),
                    )
                )

                self.private_pages[
                    (document_id, number)
                ] = page["text"]

        index_root = (
            ROOT
            / "data"
            / "user_uploads"
            / "indexes"
        )

        if not index_root.exists():

            return

        if not list(index_root.glob("run_*")):

            return

        index_directory, manifest = latest_index()

        chunk_file = (
            Path(index_directory)
            / "user_chunks.jsonl"
        )

        expected_hash = manifest.get(
            "chunk_artifact_sha256"
        )

        if not expected_hash:

            raise ValueError(
                "Private chunk manifest hash missing"
            )

        if (
            sha256_file(chunk_file).lower()
            != expected_hash.lower()
        ):

            raise ValueError(
                "Private index integrity check failed"
            )

        for row in read_jsonl(chunk_file):

            document_id = row["document_id"]

            if document_id not in self.catalog:

                raise ValueError(
                    "Private index contains unknown document"
                )

            chunk_id = row["chunk_id"]

            if chunk_id in self.chunks:

                raise ValueError(
                    "Duplicate chunk identifier"
                )

            self.chunks[chunk_id] = row

    def get_document(self, document_id):

        if document_id not in self.catalog:

            raise ValueError(
                "Unknown document identifier"
            )

        return self.catalog[document_id]

    def get_page(self, document_id, number):

        metadata = self.get_document(document_id)

        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or number < 1
            or number > metadata["page_count"]
        ):

            raise ValueError(
                "Invalid PDF page number"
            )

        path = metadata["path"]

        actual_hash = sha256_file(path)

        if (
            actual_hash.lower()
            != metadata["sha256"].lower()
        ):

            raise ValueError(
                "Original PDF integrity check failed"
            )

        with fitz.open(str(path)) as document:

            if document.page_count != metadata["page_count"]:

                raise ValueError(
                    "PDF page count mismatch"
                )

            page = document.load_page(number - 1)

            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(1.5, 1.5),
                alpha=False,
            )

            return {
                "document_id": document_id,
                "title": metadata["title"],
                "pdf_page": number,
                "page_count": metadata["page_count"],
                "sha256": actual_hash,
                "integrity_verified": True,
                "native_text": page.get_text("text"),
                "image": pixmap.tobytes("png"),
                "path": path,
                "scope": metadata["scope"],
            }

    def verify_citation(self, chunk_id):

        if chunk_id not in self.chunks:

            raise ValueError(
                "Unknown citation chunk"
            )

        row = self.chunks[chunk_id]

        document_id = row["document_id"]

        metadata = self.get_document(document_id)

        number = page_number(row)

        page = self.get_page(
            document_id,
            number,
        )

        text = source_text(row)

        if not text.strip():

            raise ValueError(
                "Empty citation source"
            )

        source_hash = row.get(
            "source_sha256", ""
        )

        if (
            source_hash.lower()
            != metadata["sha256"].lower()
        ):

            raise ValueError(
                "Citation document hash mismatch"
            )

        stored_hash = row.get("text_sha256")

        if stored_hash:

            if (
                sha256_text(text).lower()
                != stored_hash.lower()
            ):

                raise ValueError(
                    "Citation text hash mismatch"
                )

        offsets_verified = None

        if metadata["scope"] == "Private":

            private_text = self.private_pages.get(
                (document_id, number)
            )

            if private_text is None:

                raise ValueError(
                    "Missing private source page"
                )

            start = int(row["start_char"])

            end = int(
                row["end_char_exclusive"]
            )

            if (
                start < 0
                or end <= start
                or end > len(private_text)
                or private_text[start:end] != text
            ):

                raise ValueError(
                    "Private citation offset mismatch"
                )

            offsets_verified = True

        page_match = (
            normalized(text)
            in normalized(page["native_text"])
        )

        return {
            "chunk_id": chunk_id,
            "document_id": document_id,
            "title": metadata["title"],
            "pdf_page": number,
            "source_text": text,
            "source_sha256": source_hash,
            "pdf_integrity_verified": True,
            "indexed_source_verified": True,
            "native_page_text_match": page_match,
            "private_offsets_verified": offsets_verified,
            "semantic_entailment_verified": False,
            "page": page,
        }


@st.cache_resource(show_spinner=False)
def load_viewer():

    return CitationPDFViewer()


def record_operation(run, operation):

    if run is None:

        return

    event = {
        "operation": operation,
        "time": datetime.now().isoformat(),
    }

    with open(
        Path(run) / "viewer_events.jsonl",
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps(event) + "\n"
        )


def render_viewer(run=None):

    st.title("Citation & PDF Source Viewer")

    st.caption(
        "Inspect original PDF pages and citation evidence."
    )

    st.warning(
        "Source integrity does not prove semantic "
        "correctness of an AI-generated claim."
    )

    try:

        with st.spinner(
            "Loading verified document catalog..."
        ):

            viewer = load_viewer()

    except Exception as error:

        st.error(
            f"Unable to load viewer: {error}"
        )

        return

    scope = st.radio(
        "Document collection",
        ["NIST", "Private"],
        horizontal=True,
        key="citation_viewer_scope",
    )

    documents = [

        document_id

        for document_id, metadata
        in viewer.catalog.items()

        if metadata["scope"] == scope

    ]

    if not documents:

        st.info(
            "No documents available in this collection."
        )

        return

    document_id = st.selectbox(
        "Select document",
        documents,
        format_func=lambda item: (
            f"{item} | "
            f"{viewer.catalog[item]['title']}"
        ),
        key="citation_viewer_document",
    )

    metadata = viewer.get_document(document_id)

    number = st.number_input(
        "PDF page",
        min_value=1,
        max_value=metadata["page_count"],
        value=1,
        step=1,
        key=f"citation_page_{document_id}",
    )

    page = None

    if st.button(
        "Open original PDF page",
        key="citation_open_page",
    ):

        try:

            page = viewer.get_page(
                document_id,
                int(number),
            )

            st.session_state[
                "citation_current_page"
            ] = (
                document_id,
                int(number),
            )

            record_operation(
                run,
                "nist_pdf_view"
                if scope == "NIST"
                else "private_pdf_view",
            )

        except Exception as error:

            st.error(str(error))

    selected_page = st.session_state.get(
        "citation_current_page"
    )

    if selected_page == (
        document_id,
        int(number),
    ):

        if page is None:

            try:

                page = viewer.get_page(
                    document_id,
                    int(number),
                )

            except Exception as error:

                st.error(str(error))

        if page is not None:

            st.success(
                "Original PDF SHA-256 integrity verified"
            )

            st.subheader(
                f"{page['title']} | "
                f"Page {page['pdf_page']} "
                f"of {page['page_count']}"
            )

            st.image(
                page["image"],
                use_container_width=True,
            )

            with st.expander(
                "PDF integrity metadata"
            ):

                st.json({
                    "document_id": document_id,
                    "pdf_page": page["pdf_page"],
                    "sha256": page["sha256"],
                    "collection": scope,
                })

            st.download_button(
                "Download original PDF",
                data=page["path"].read_bytes(),
                file_name=(
                    f"{document_id}.pdf"
                ),
                mime="application/pdf",
                key="citation_pdf_download",
            )

    st.divider()

    st.subheader("Citation evidence")

    matching_chunks = [

        chunk_id

        for chunk_id, row
        in viewer.chunks.items()

        if (
            row["document_id"] == document_id
            and page_number(row) == int(number)
        )

    ]

    selected_chunk = None

    if matching_chunks:

        selected_chunk = st.selectbox(
            "Indexed citation chunk",
            matching_chunks,
            key=f"chunk_{document_id}_{number}",
        )

    else:

        st.info(
            "No indexed citation chunks on this page."
        )

    pasted_chunk = st.text_input(
        "Or paste a chunk identifier",
        placeholder="DOC004_P0010_F0001",
        key="citation_pasted_chunk",
    )

    if st.button(
        "Verify citation and view source",
        key="citation_verify_button",
    ):

        chunk_id = (
            pasted_chunk.strip()
            or selected_chunk
        )

        if not chunk_id:

            st.warning(
                "Select or enter a citation identifier."
            )

            return

        try:

            result = viewer.verify_citation(
                chunk_id
            )

            if (
                result["page"]["scope"]
                != scope
            ):

                st.error(
                    "Citation belongs to a different collection."
                )

                return

            st.success(
                "Citation source and PDF integrity verified."
            )

            st.write(
                f"Document: {result['title']}"
            )

            st.write(
                f"PDF page: {result['pdf_page']}"
            )

            st.code(
                result["chunk_id"],
                language="text",
            )

            st.info(
                result["source_text"]
            )

            if result["native_page_text_match"]:

                st.success(
                    "Indexed text matches native PDF page text "
                    "after whitespace normalization."
                )

            else:

                st.warning(
                    "Indexed source is available, but a direct "
                    "native-page substring match was not established. "
                    "Compare the original page visually."
                )

            if result["private_offsets_verified"]:

                st.success(
                    "Private source character offsets verified."
                )

            st.image(
                result["page"]["image"],
                use_container_width=True,
            )

            record_operation(
                run,
                "nist_citation_verified"
                if scope == "NIST"
                else "private_citation_verified",
            )

        except Exception as error:

            st.error(str(error))


def expect_rejection(function):

    try:

        function()

    except ValueError:

        return True

    return False


def run_controlled_tests(viewer):

    nist_id = "DOC004"

    nist_page = viewer.get_page(
        nist_id,
        10,
    )

    nist_citation = viewer.verify_citation(
        "DOC004_P0010_F0001"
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
            "No indexed private documents available. "
            "Complete Step 51 or Step 53 first."
        )

    private_citation = viewer.verify_citation(
        private_chunks[0]
    )

    return {

        "original_document_count": (
            viewer.original_documents == 15
        ),

        "original_chunk_count": (
            viewer.original_chunks == 10442
        ),

        "nist_pdf_integrity": (
            nist_page["integrity_verified"]
        ),

        "actual_pdf_page_rendered": (
            nist_page["image"].startswith(
                b"\x89PNG\r\n\x1a\n"
            )
        ),

        "nist_citation_verified": (
            nist_citation[
                "indexed_source_verified"
            ]
            and nist_citation["pdf_page"] == 10
        ),

        "private_citation_verified": (
            private_citation[
                "indexed_source_verified"
            ]
        ),

        "private_character_offsets": (
            private_citation[
                "private_offsets_verified"
            ] is True
        ),

        "unknown_document_rejected": (
            expect_rejection(
                lambda: viewer.get_page(
                    "DOC999",
                    1,
                )
            )
        ),

        "negative_page_rejected": (
            expect_rejection(
                lambda: viewer.get_page(
                    nist_id,
                    -1,
                )
            )
        ),

        "boolean_page_rejected": (
            expect_rejection(
                lambda: viewer.get_page(
                    nist_id,
                    True,
                )
            )
        ),

        "out_of_range_page_rejected": (
            expect_rejection(
                lambda: viewer.get_page(
                    nist_id,
                    999999,
                )
            )
        ),

        "fabricated_citation_rejected": (
            expect_rejection(
                lambda: viewer.verify_citation(
                    "FAKE_CITATION"
                )
            )
        ),

        "arbitrary_file_path_rejected": (
            expect_rejection(
                lambda: viewer.get_page(
                    "../unknown.pdf",
                    1,
                )
            )
        ),

    }


def available_port():

    with socket.socket() as server:

        server.bind(
            ("127.0.0.1", 0)
        )

        return server.getsockname()[1]


def wait_for_frontend(process, address):

    deadline = time.monotonic() + 90

    while time.monotonic() < deadline:

        if process.poll() is not None:

            return False

        try:

            with urllib.request.urlopen(
                address + "/_stcore/health",
                timeout=2,
            ) as response:

                if response.status == 200:

                    return True

        except Exception:

            time.sleep(0.5)

    return False


def stop_process(process):

    if process is None:

        return True

    if process.poll() is None:

        process.terminate()

        try:

            process.wait(timeout=10)

        except subprocess.TimeoutExpired:

            process.kill()
            process.wait(timeout=10)

    return process.poll() is not None


def app_main(run):

    st.set_page_config(
        page_title=PROJECT,
        page_icon="📚",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b1322;
            color: #e2e8f0;
        }
        h1, h2, h3 {
            color: #67e8f9;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.title(PROJECT)

    st.sidebar.caption(TAGLINE)

    st.sidebar.success(
        "Local PDF workspace"
    )

    render_viewer(run)


def main():

    started = time.monotonic()

    run = OUTPUT / (
        "run_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    run.mkdir(
        parents=True,
        exist_ok=True,
    )

    process = None

    tests = {}

    frontend_started = False

    errors = []

    print("=" * 60)

    print("CITEVEYRA AI")

    print(
        "STEP 54 - CITATION & PDF SOURCE VIEWER"
    )

    print("=" * 60)

    try:

        viewer = CitationPDFViewer()

        tests = run_controlled_tests(
            viewer
        )

        for name, passed in tests.items():

            print(
                f"{'PASS' if passed else 'FAIL'}"
                f" - {name}"
            )

        if not all(tests.values()):

            raise RuntimeError(
                "Controlled viewer tests failed"
            )

        port = available_port()

        address = (
            f"http://127.0.0.1:{port}"
        )

        command = [

            sys.executable,

            "-m",

            "streamlit",

            "run",

            str(Path(__file__).resolve()),

            "--server.address=127.0.0.1",

            f"--server.port={port}",

            "--server.headless=true",

            "--browser.gatherUsageStats=false",

            "--",

            "--app",

            "--run",

            str(run),

        ]

        with open(
            run / "streamlit.log",
            "w",
            encoding="utf-8",
        ) as log:

            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        frontend_started = (
            wait_for_frontend(
                process,
                address,
            )
        )

        if not frontend_started:

            raise RuntimeError(
                "Streamlit startup failed. "
                "Check streamlit.log."
            )

        print(
            "PASS - Viewer frontend startup"
        )

        print(
            f"\nApplication: {address}"
        )

        webbrowser.open(address)

        print(
            "\nComplete all four browser operations."
        )

        print(
            "Then press Ctrl+C in this CMD."
        )

        while process.poll() is None:

            time.sleep(1)

    except KeyboardInterrupt:

        print(
            "\nStopping Citation PDF Viewer..."
        )

    except Exception as error:

        errors.append(str(error))

        print(f"ERROR: {error}")

    finally:

        server_stopped = stop_process(
            process
        )

    event_file = (
        run / "viewer_events.jsonl"
    )

    observed = set()

    if event_file.exists():

        for event in read_jsonl(
            event_file
        ):

            observed.add(
                event["operation"]
            )

    required = {

        "nist_pdf_view",

        "nist_citation_verified",

        "private_pdf_view",

        "private_citation_verified",

    }

    stage_passed = (

        bool(tests)

        and all(tests.values())

        and frontend_started

        and required.issubset(observed)

        and server_stopped

        and not errors

    )

    status = (

        "CITATION_PDF_VIEWER_IMPLEMENTATION_PASSED"

        if stage_passed

        else "REVIEW_REQUIRED"

    )

    summary = {

        "project": PROJECT,

        "step": 54,

        "controlled_tests": tests,

        "controlled_tests_passed": sum(
            bool(value)
            for value in tests.values()
        ),

        "controlled_tests_total": len(tests),

        "frontend_started": frontend_started,

        "successful_ui_operations": sorted(
            observed
        ),

        "required_ui_operations": sorted(
            required
        ),

        "required_operations_passed": len(
            required & observed
        ),

        "frontend_stopped": server_stopped,

        "public_network_exposure": False,

        "automatic_factual_answer_publication": False,

        "independent_semantic_accuracy_evaluated": False,

        "pixel_level_highlighting_implemented": False,

        "unified_application_integration_tested": False,

        "stage_passed": stage_passed,

        "status": status,

        "errors": errors,

        "processing_seconds": round(
            time.monotonic() - started,
            2,
        ),

    }

    write_json(
        run / "citation_pdf_viewer_summary.json",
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

        position = sys.argv.index("--run")

        app_main(
            Path(sys.argv[position + 1])
        )

    else:

        main()
