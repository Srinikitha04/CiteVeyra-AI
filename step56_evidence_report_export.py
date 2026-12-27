
from __future__ import annotations

import csv
import json
import subprocess
import sys
import textwrap
import time
import uuid
import webbrowser

from datetime import datetime
from pathlib import Path

import fitz
import streamlit as st

from step54_citation_pdf_viewer import (
    CitationPDFViewer,
    load_viewer,
    sha256_file,
    available_port,
    wait_for_frontend,
    stop_process,
    write_json,
    read_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "outputs"
    / "evidence_report_export"
)

PRIVATE_OUTPUT = (
    ROOT
    / "data"
    / "user_uploads"
    / "evidence_exports"
)

PROJECT = "CiteVeyra AI"

TAGLINE = "Beyond documents. Grounded in evidence."


def timestamp():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def safe_csv(value):

    if not isinstance(value, str):

        return value

    if value.lstrip().startswith(
        ("=", "+", "-", "@", "\t", "\r")
    ):

        return "'" + value

    return value


def ascii_text(value):

    return str(value).encode(
        "ascii",
        errors="replace",
    ).decode("ascii")


def make_report_pdf(records, destination):

    report = fitz.open()

    try:

        for index, record in enumerate(
            records,
            start=1,
        ):

            cover = report.new_page(
                width=595,
                height=842,
            )

            cover.draw_rect(

                fitz.Rect(0, 0, 595, 115),

                color=(0.04, 0.08, 0.15),

                fill=(0.04, 0.08, 0.15),

            )

            cover.insert_text(

                (40, 45),

                PROJECT,

                fontsize=24,

                fontname="hebo",

                color=(0.40, 0.90, 0.98),

            )

            cover.insert_text(

                (40, 70),

                TAGLINE,

                fontsize=11,

                color=(1, 1, 1),

            )

            cover.insert_text(

                (40, 93),

                "Citation Evidence Report",

                fontsize=13,

                color=(1, 1, 1),

            )

            labels = [

                f"Evidence reference: {index}",

                f"Collection: {record['scope']}",

                f"Document: {record['document_id']}",

                f"Title: {record['title']}",

                f"PDF page: {record['pdf_page']}",

                f"Chunk: {record['chunk_id']}",

                "PDF integrity: VERIFIED",

                "Indexed source integrity: VERIFIED",

                "Native PDF page text match: "

                + str(
                    record[
                        "native_page_text_match"
                    ]
                ),

                "Source SHA-256:",

                record["source_sha256"],

            ]

            y = 150

            for label in labels:

                for line in textwrap.wrap(

                    ascii_text(label),

                    width=82,

                ):

                    cover.insert_text(

                        (40, y),

                        line,

                        fontsize=10,

                        color=(0.12, 0.18, 0.25),

                    )

                    y += 17

            cover.insert_text(

                (40, 420),

                "Source evidence",

                fontsize=15,

                fontname="hebo",

                color=(0.04, 0.30, 0.45),

            )

            preview = ascii_text(
                record["quote"]
            )

            lines = textwrap.wrap(
                preview,
                width=84,
            )

            max_lines = 19

            for i, line in enumerate(
                lines[:max_lines]
            ):

                cover.insert_text(

                    (40, 445 + i * 13),

                    line,

                    fontsize=10,

                )

            if len(lines) > max_lines:

                cover.insert_text(

                    (40, 705),

                    "Full source text is preserved in evidence.json.",

                    fontsize=10,

                )

            cover.insert_text(

                (40, 745),

                "Original PDF page follows.",

                fontsize=11,

                fontname="hebo",

            )

            cover.insert_text(

                (40, 770),

                "Source integrity is not a semantic correctness assessment.",

                fontsize=9,

            )

            if record["scope"] == "Private":

                cover.insert_text(

                    (40, 795),

                    "PRIVATE DOCUMENT - DO NOT PUBLISH",

                    fontsize=12,

                    fontname="hebo",

                    color=(0.75, 0.10, 0.10),

                )

            pdf_page = report.new_page(
                width=595,
                height=842,
            )

            pdf_page.insert_text(

                (25, 25),

                (
                    f"{record['document_id']} | "
                    f"Original PDF page "
                    f"{record['pdf_page']}"
                ),

                fontsize=9,

            )

            pdf_page.insert_image(

                fitz.Rect(
                    25,
                    40,
                    570,
                    817,
                ),

                stream=record["page_image"],

                keep_proportion=True,

            )

        report.set_metadata({

            "title":
                "CiteVeyra AI Evidence Report",

            "author":
                "CiteVeyra AI",

            "subject":
                "Document source evidence and provenance",

        })

        report.save(
            str(destination),
            garbage=4,
            deflate=True,
        )

    finally:

        report.close()


class EvidenceExporter:

    def __init__(self, viewer):

        self.viewer = viewer

    def collect(self, chunk_ids, scope):

        if scope not in (
            "NIST",
            "Private",
        ):

            raise ValueError(
                "Invalid export scope"
            )

        if not isinstance(
            chunk_ids,
            (list, tuple),
        ):

            raise ValueError(
                "Citation identifiers must be a list"
            )

        chunk_ids = list(
            dict.fromkeys(chunk_ids)
        )

        if not chunk_ids:

            raise ValueError(
                "Select at least one citation"
            )

        if len(chunk_ids) > 10:

            raise ValueError(
                "Maximum 10 citation references per report"
            )

        records = []

        for chunk_id in chunk_ids:

            if (
                chunk_id
                not in self.viewer.chunks
            ):

                raise ValueError(
                    "Unknown citation identifier"
                )

            row = self.viewer.chunks[
                chunk_id
            ]

            document_id = row[
                "document_id"
            ]

            metadata = (
                self.viewer.get_document(
                    document_id
                )
            )

            if metadata["scope"] != scope:

                raise ValueError(
                    "Cross-collection export rejected"
                )

            result = (
                self.viewer.verify_citation(
                    chunk_id
                )
            )

            records.append({

                "scope":
                    scope,

                "document_id":
                    result["document_id"],

                "title":
                    result["title"],

                "pdf_page":
                    result["pdf_page"],

                "chunk_id":
                    result["chunk_id"],

                "quote":
                    result["source_text"],

                "source_sha256":
                    result["source_sha256"],

                "pdf_integrity_verified":
                    result[
                        "pdf_integrity_verified"
                    ],

                "indexed_source_verified":
                    result[
                        "indexed_source_verified"
                    ],

                "native_page_text_match":
                    result[
                        "native_page_text_match"
                    ],

                "private_offsets_verified":
                    result[
                        "private_offsets_verified"
                    ],

                "semantic_entailment_verified":
                    False,

                "page_image":
                    result["page"]["image"],

                "source_path":
                    result["page"]["path"],

            })

        return records

    def export(self, chunk_ids, scope, run):

        records = self.collect(
            chunk_ids,
            scope,
        )

        export_id = (

            "report_"

            + timestamp()

            + "_"

            + uuid.uuid4().hex[:8]

        )

        if scope == "Private":

            destination = (
                PRIVATE_OUTPUT
                / export_id
            )

        else:

            destination = (
                Path(run)
                / "nist_reports"
                / export_id
            )

        destination.mkdir(
            parents=True,
            exist_ok=False,
        )

        original_hashes = {

            str(record["source_path"]):

            sha256_file(
                record["source_path"]
            )

            for record in records

        }

        export_records = []

        for record in records:

            clean = {

                key: value

                for key, value
                in record.items()

                if key not in {

                    "page_image",

                    "source_path",

                }

            }

            export_records.append(
                clean
            )

        manifest = {

            "project":
                PROJECT,

            "report_id":
                export_id,

            "collection":
                scope,

            "generated_at":
                datetime.now().isoformat(),

            "citation_count":
                len(export_records),

            "private_report":
                scope == "Private",

            "automatic_publication":
                False,

            "semantic_accuracy_verified":
                False,

            "citations":
                export_records,

        }

        json_path = (
            destination
            / "evidence.json"
        )

        csv_path = (
            destination
            / "evidence.csv"
        )

        pdf_path = (
            destination
            / "evidence.pdf"
        )

        write_json(
            json_path,
            manifest,
        )

        with open(

            csv_path,

            "w",

            encoding="utf-8-sig",

            newline="",

        ) as file:

            writer = csv.DictWriter(

                file,

                fieldnames=list(
                    export_records[0].keys()
                ),

                quoting=csv.QUOTE_ALL,

            )

            writer.writeheader()

            for record in export_records:

                writer.writerow({

                    key: safe_csv(value)

                    for key, value
                    in record.items()

                })

        make_report_pdf(
            records,
            pdf_path,
        )

        for path, expected in (
            original_hashes.items()
        ):

            if (
                sha256_file(path)
                != expected
            ):

                raise RuntimeError(
                    "Original PDF changed"
                )

        file_hashes = {

            path.name:
                sha256_file(path)

            for path in (

                json_path,

                csv_path,

                pdf_path,

            )

        }

        write_json(

            destination
            / "report_integrity.json",

            file_hashes,

        )

        verified = (
            self.verify_export(
                destination,
                export_records,
            )
        )

        return {

            "report_id":
                export_id,

            "scope":
                scope,

            "directory":
                str(destination),

            "citation_count":
                len(records),

            "json":
                json_path,

            "csv":
                csv_path,

            "pdf":
                pdf_path,

            "verified":
                verified,

            "original_pdfs_preserved":
                True,

            "file_hashes":
                file_hashes,

        }

    def verify_export(
        self,
        directory,
        expected_records,
    ):

        directory = Path(
            directory
        )

        manifest = json.loads(

            (
                directory
                / "evidence.json"
            ).read_text(
                encoding="utf-8"
            )

        )

        if (
            manifest["citations"]
            != expected_records
        ):

            raise RuntimeError(
                "JSON evidence mismatch"
            )

        with open(

            directory / "evidence.csv",

            encoding="utf-8-sig",

            newline="",

        ) as file:

            csv_records = list(
                csv.DictReader(file)
            )

        if (
            len(csv_records)
            != len(expected_records)
        ):

            raise RuntimeError(
                "CSV record count mismatch"
            )

        for actual, expected in zip(
            csv_records,
            expected_records,
        ):

            if (

                actual["chunk_id"]
                != expected["chunk_id"]

                or actual["quote"]
                != safe_csv(
                    expected["quote"]
                )

            ):

                raise RuntimeError(
                    "CSV evidence mismatch"
                )

        with fitz.open(

            str(
                directory
                / "evidence.pdf"
            )

        ) as pdf:

            if (

                pdf.page_count

                != len(expected_records) * 2

            ):

                raise RuntimeError(
                    "PDF evidence page count mismatch"
                )

            for index in range(
                len(expected_records)
            ):

                original_page = pdf.load_page(
                    index * 2 + 1
                )

                if not original_page.get_images():

                    raise RuntimeError(
                        "Original page image missing"
                    )

        hashes = json.loads(

            (
                directory
                / "report_integrity.json"
            ).read_text(
                encoding="utf-8"
            )

        )

        for filename, expected in (
            hashes.items()
        ):

            if (

                sha256_file(
                    directory / filename
                )

                != expected

            ):

                raise RuntimeError(
                    "Export artifact hash mismatch"
                )

        return True


def expect_rejection(function):

    try:

        function()

    except ValueError:

        return True

    return False


def controlled_tests(run):

    viewer = CitationPDFViewer()

    exporter = EvidenceExporter(
        viewer
    )

    nist_id = (
        "DOC004_P0010_F0001"
    )

    private_ids = [

        chunk_id

        for chunk_id, row
        in viewer.chunks.items()

        if viewer.catalog[
            row["document_id"]
        ]["scope"] == "Private"

    ]

    if not private_ids:

        raise RuntimeError(
            "No private citations available"
        )

    private_id = private_ids[0]

    # Actual report generation.

    nist = exporter.export(

        [nist_id],

        "NIST",

        run,

    )

    private = exporter.export(

        [private_id],

        "Private",

        run,

    )

    nist_manifest = json.loads(

        nist["json"].read_text(
            encoding="utf-8"
        )

    )

    return {

        "nist_json_export":
            nist["json"].is_file(),

        "nist_csv_export":
            nist["csv"].is_file(),

        "nist_pdf_export":
            nist["pdf"].is_file(),

        "nist_report_integrity":
            nist["verified"],

        "private_report_integrity":
            private["verified"],

        "private_storage_isolation":
            Path(
                private["directory"]
            ).resolve().is_relative_to(
                PRIVATE_OUTPUT.resolve()
            ),

        "nist_report_has_no_private_citations":

            all(

                record["scope"] == "NIST"

                for record
                in nist_manifest["citations"]

            ),

        "absolute_source_paths_not_exported":

            all(

                "source_path" not in record

                for record
                in nist_manifest["citations"]

            ),

        "mixed_collection_rejected":

            expect_rejection(

                lambda: exporter.collect(

                    [nist_id, private_id],

                    "NIST",

                )

            ),

        "fabricated_citation_rejected":

            expect_rejection(

                lambda: exporter.collect(

                    ["FAKE_CITATION"],

                    "NIST",

                )

            ),

        "empty_export_rejected":

            expect_rejection(

                lambda: exporter.collect(

                    [],

                    "NIST",

                )

            ),

        "duplicate_citations_removed":

            len(

                exporter.collect(

                    [nist_id, nist_id],

                    "NIST",

                )

            ) == 1,

        "csv_formula_protection":

            safe_csv(
                "=1+1"
            ) == "'=1+1",

        "original_pdfs_preserved":

            nist["original_pdfs_preserved"]

            and

            private["original_pdfs_preserved"],

        "semantic_verification_not_claimed":

            nist_manifest[
                "semantic_accuracy_verified"
            ] is False,

    }


def record_event(run, operation):

    with open(

        Path(run)
        / "export_events.jsonl",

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


def app_main(run):

    st.set_page_config(

        page_title=PROJECT,

        page_icon="📄",

        layout="wide",

    )

    st.sidebar.title(
        PROJECT
    )

    st.sidebar.caption(
        TAGLINE
    )

    st.title(
        "Evidence Report Export"
    )

    st.caption(

        "Generate PDF, CSV and JSON reports "
        "from existing verified source citations."

    )

    st.warning(

        "Reports contain source evidence, not "
        "independently verified AI conclusions."

    )

    with st.spinner(
        "Loading document catalog..."
    ):

        viewer = load_viewer()

    exporter = EvidenceExporter(
        viewer
    )

    scope = st.radio(

        "Document collection",

        ["NIST", "Private"],

        horizontal=True,

    )

    if scope == "Private":

        st.warning(

            "Private reports can contain personal "
            "information. Keep them in local storage."

        )

    documents = [

        document_id

        for document_id, item
        in viewer.catalog.items()

        if item["scope"] == scope

    ]

    if not documents:

        st.info(
            "No documents available"
        )

        return

    document_id = st.selectbox(

        "Select document",

        documents,

        format_func=lambda item: (

            f"{item} | "

            f"{viewer.catalog[item]['title']}"

        ),

    )

    available = [

        chunk_id

        for chunk_id, row
        in viewer.chunks.items()

        if row["document_id"] == document_id

    ]

    selected = st.multiselect(

        "Select citation references (maximum 10)",

        available,

        default=[],

        key=f"report_selection_{document_id}",

    )

    if st.button(
        "Generate evidence report",
        type="primary",
    ):

        if not selected:

            st.warning(
                "Select at least one citation."
            )

        else:

            try:

                with st.spinner(

                    "Verifying evidence and "
                    "generating reports..."

                ):

                    result = exporter.export(

                        selected,

                        scope,

                        run,

                    )

                st.session_state[

                    f"export_result_{scope}_{document_id}"

                ] = result

                record_event(

                    run,

                    "nist_report_exported"

                    if scope == "NIST"

                    else "private_report_exported",

                )

            except Exception as error:

                st.error(
                    str(error)
                )

    result = st.session_state.get(

        f"export_result_{scope}_{document_id}"

    )

    if result:

        if result["verified"]:

            st.success(

                "Evidence reports generated "
                "and validated successfully."

            )

        col1, col2 = st.columns(2)

        col1.metric(

            "Verified citation references",

            result["citation_count"],

        )

        col2.metric(

            "Report formats",

            3,

        )

        st.subheader(
            "Download reports"
        )

        columns = st.columns(3)

        formats = [

            (

                "pdf",

                "Download PDF",

                "application/pdf",

            ),

            (

                "csv",

                "Download CSV",

                "text/csv",

            ),

            (

                "json",

                "Download JSON",

                "application/json",

            ),

        ]

        for column, configuration in zip(

            columns,

            formats,

        ):

            key, label, mime = (
                configuration
            )

            with column:

                st.download_button(

                    label,

                    data=result[key].read_bytes(),

                    file_name=(
                        f"{scope.lower()}_evidence.{key}"
                    ),

                    mime=mime,

                    key=f"report_download_{scope}_{key}",

                )

        with st.expander(
            "Report integrity metadata"
        ):

            st.json(
                result["file_hashes"]
            )

        st.caption(
            "Saved locally to:"
        )

        st.code(
            result["directory"],
            language="text",
        )


def main():

    started = time.monotonic()

    run = OUTPUT / (

        "run_" + timestamp()

    )

    run.mkdir(

        parents=True,

        exist_ok=True,

    )

    tests = {}

    errors = []

    process = None

    frontend_started = False

    print("=" * 60)

    print("CITEVEYRA AI")

    print(
        "STEP 56 - EVIDENCE REPORT EXPORT"
    )

    print("=" * 60)

    try:

        tests = controlled_tests(
            run
        )

        for name, value in tests.items():

            print(

                f"{'PASS' if value else 'FAIL'}"

                f" - {name}"

            )

        if not all(tests.values()):

            raise RuntimeError(

                "Controlled evidence export tests failed"

            )

        port = available_port()

        address = (

            f"http://127.0.0.1:{port}"

        )

        with open(

            run / "frontend.log",

            "w",

            encoding="utf-8",

        ) as log:

            process = subprocess.Popen(

                [

                    sys.executable,

                    "-m",

                    "streamlit",

                    "run",

                    str(
                        Path(__file__).resolve()
                    ),

                    "--server.address=127.0.0.1",

                    f"--server.port={port}",

                    "--server.headless=true",

                    "--browser.gatherUsageStats=false",

                    "--",

                    "--app",

                    "--run",

                    str(run),

                ],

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

                "Export frontend startup failed"

            )

        print(
            "PASS - Export frontend startup"
        )

        print(

            f"\nApplication: {address}"

        )

        webbrowser.open(
            address
        )

        print(

            "Generate one NIST report "

            "and one private report."

        )

        print(
            "Then press Ctrl+C."
        )

        while process.poll() is None:

            time.sleep(1)

    except KeyboardInterrupt:

        print(
            "\nStopping evidence report workspace..."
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
            stop_process(process)
        )

    observed = set()

    event_file = (

        run / "export_events.jsonl"

    )

    if event_file.exists():

        for event in read_jsonl(
            event_file
        ):

            observed.add(
                event["operation"]
            )

    required = {

        "nist_report_exported",

        "private_report_exported",

    }

    passed = (

        bool(tests)

        and all(tests.values())

        and frontend_started

        and required.issubset(
            observed
        )

        and frontend_stopped

        and not errors

    )

    status = (

        "EVIDENCE_REPORT_EXPORT_IMPLEMENTATION_PASSED"

        if passed

        else "REVIEW_REQUIRED"

    )

    summary = {

        "project":
            PROJECT,

        "step":
            56,

        "controlled_tests":
            tests,

        "controlled_tests_passed":
            sum(
                bool(value)
                for value in tests.values()
            ),

        "controlled_tests_total":
            len(tests),

        "report_formats":
            ["PDF", "CSV", "JSON"],

        "frontend_started":
            frontend_started,

        "successful_ui_operations":
            sorted(observed),

        "required_ui_operations":
            sorted(required),

        "required_operations_passed":
            len(required & observed),

        "private_report_storage_separate":
            tests.get(
                "private_storage_isolation",
                False,
            ),

        "original_pdfs_preserved":
            tests.get(
                "original_pdfs_preserved",
                False,
            ),

        "frontend_stopped":
            frontend_stopped,

        "automatic_publication":
            False,

        "public_network_exposure":
            False,

        "unified_application_integration_tested":
            False,

        "independent_semantic_accuracy_evaluated":
            False,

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

        run / "evidence_export_summary.json",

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

        run = Path(

            sys.argv[

                sys.argv.index("--run") + 1

            ]

        )

        app_main(run)

    else:

        main()
