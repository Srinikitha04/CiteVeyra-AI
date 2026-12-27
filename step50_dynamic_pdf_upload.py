
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path

import fitz

from step27_multi_document_qa import load_corpus

from step47_fastapi_backend import available_port

from step49_streamlit_frontend import (
    wait_for_frontend,
    stop_process
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "dynamic_pdf_upload"

STORAGE = ROOT / "data" / "user_uploads" / "validated"

PROJECT = "CiteVeyra AI"
STEP = 50

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 100
MAX_TEXT_CHARS = 2_000_000


def timestamp():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def sha256_bytes(data):

    return hashlib.sha256(data).hexdigest()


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


class UploadRejected(Exception):

    pass


class PDFUploadManager:

    def __init__(
        self,
        storage,
        known_hashes=None
    ):

        self.storage = Path(storage)

        self.storage.mkdir(
            parents=True,
            exist_ok=True
        )

        self.known_hashes = set(
            known_hashes or []
        )

    def process(self, filename, data):

        if not isinstance(filename, str):

            raise UploadRejected(
                "Invalid filename"
            )

        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or "\x00" in filename
        ):

            raise UploadRejected(
                "Unsafe filename"
            )

        if not filename.lower().endswith(".pdf"):

            raise UploadRejected(
                "Only PDF files are permitted"
            )

        if not data:

            raise UploadRejected(
                "Empty PDF file"
            )

        if len(data) > MAX_BYTES:

            raise UploadRejected(
                "PDF exceeds 10 MB limit"
            )

        if not data.startswith(b"%PDF-"):

            raise UploadRejected(
                "Invalid PDF signature"
            )

        digest = sha256_bytes(data)

        if digest in self.known_hashes:

            raise UploadRejected(
                "Document already exists in original corpus"
            )

        destination = self.storage / digest

        if destination.exists():

            raise UploadRejected(
                "Duplicate uploaded document"
            )

        pages = []
        total_chars = 0
        text_pages = 0

        try:

            with fitz.open(
                stream=data,
                filetype="pdf"
            ) as document:

                if not document.is_pdf:

                    raise UploadRejected(
                        "Content is not a PDF"
                    )

                if document.needs_pass:

                    raise UploadRejected(
                        "Password-protected PDFs are not supported"
                    )

                if document.page_count < 1:

                    raise UploadRejected(
                        "PDF has no pages"
                    )

                if document.page_count > MAX_PAGES:

                    raise UploadRejected(
                        "PDF exceeds 100-page limit"
                    )

                metadata = document.metadata or {}

                page_count = document.page_count

                for index in range(page_count):

                    page = document.load_page(index)

                    text = page.get_text("text")

                    total_chars += len(text)

                    if total_chars > MAX_TEXT_CHARS:

                        raise UploadRejected(
                            "Extracted text exceeds allowed limit"
                        )

                    if text.strip():

                        text_pages += 1

                    pages.append({
                        "page_number": index + 1,
                        "text": text,
                        "characters": len(text),
                        "native_text_available":
                            bool(text.strip())
                    })

        except UploadRejected:

            raise

        except Exception as error:

            raise UploadRejected(
                "PDF could not be parsed safely"
            ) from error

        document_id = (
            f"USR_{digest[:16]}"
        )

        manifest = {
            "document_id": document_id,
            "original_filename": filename,
            "sha256": digest,
            "size_bytes": len(data),
            "page_count": page_count,
            "native_text_pages": text_pages,
            "pages_without_native_text":
                page_count - text_pages,
            "extracted_characters": total_chars,
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
            "uploaded_at":
                datetime.now().astimezone().isoformat(),
            "storage_location":
                str(destination),
            "original_bytes_preserved": True,
            "indexed_into_existing_corpus": False,
            "ocr_performed": False,
            "status": (
                "VALIDATED_NATIVE_TEXT"
                if text_pages == page_count
                else "VALIDATED_OCR_REVIEW_REQUIRED"
            )
        }

        temporary = (
            self.storage
            / f".pending_{digest}_{timestamp()}"
        )

        temporary.mkdir(
            parents=False,
            exist_ok=False
        )

        try:

            (temporary / "original.pdf").write_bytes(
                data
            )

            save_json(
                temporary / "metadata.json",
                manifest
            )

            save_json(
                temporary / "extracted_pages.json",
                pages
            )

            extracted_text = "\n\n".join(
                f"--- PDF PAGE {page['page_number']} ---"
                f"\n{page['text']}"
                for page in pages
            )

            (temporary / "extracted_text.txt").write_text(
                extracted_text,
                encoding="utf-8"
            )

            stored_hash = sha256_bytes(
                (temporary / "original.pdf").read_bytes()
            )

            if stored_hash != digest:

                raise RuntimeError(
                    "Stored PDF integrity failed"
                )

            temporary.rename(destination)

        except Exception:

            shutil.rmtree(
                temporary,
                ignore_errors=True
            )

            raise

        return manifest


def create_sample_pdf(
    content,
    pages=1,
    encrypted=False
):

    with fitz.open() as document:

        for index in range(pages):

            page = document.new_page()

            if content:

                page.insert_text(
                    (72, 72),
                    f"{content} - page {index + 1}",
                    fontsize=12
                )

        document.set_metadata({
            "title": "CiteVeyra Upload Test",
            "author": "CiteVeyra AI"
        })

        if encrypted:

            return document.tobytes(
                encryption=fitz.PDF_ENCRYPT_AES_256,
                owner_pw="test-owner",
                user_pw="test-user"
            )

        return document.tobytes()


def controlled_tests(run):

    test_storage = run / "controlled_test_storage"

    manager = PDFUploadManager(
        test_storage
    )

    valid = create_sample_pdf(
        "CiteVeyra PDF validation sample."
    )

    results = {}

    def check(name, operation):

        try:

            results[name] = bool(
                operation()
            )

        except Exception:

            results[name] = False

        print(
            f"{'PASS' if results[name] else 'FAIL'}"
            f" - {name}"
        )

    def rejected(
        filename,
        content,
        upload_manager=None
    ):

        target = (
            upload_manager or manager
        )

        try:

            target.process(
                filename,
                content
            )

        except UploadRejected:

            return True

        return False

    saved = manager.process(
        "valid_sample.pdf",
        valid
    )

    saved_path = Path(
        saved["storage_location"]
    )

    check(
        "valid_pdf_accepted",
        lambda:
            saved["status"]
            == "VALIDATED_NATIVE_TEXT"
    )

    check(
        "stored_pdf_hash_verified",
        lambda:
            sha256_bytes(
                (saved_path / "original.pdf").read_bytes()
            ) == sha256_bytes(valid)
    )

    check(
        "native_text_extracted",
        lambda:
            "CiteVeyra PDF validation sample."
            in (
                saved_path / "extracted_text.txt"
            ).read_text(encoding="utf-8")
    )

    check(
        "metadata_saved",
        lambda:
            read_json(
                saved_path / "metadata.json"
            )["page_count"] == 1
    )

    check(
        "duplicate_content_rejected",
        lambda:
            rejected(
                "renamed_duplicate.pdf",
                valid
            )
    )

    original_hash_manager = PDFUploadManager(
        run / "corpus_duplicate_test",
        {sha256_bytes(valid)}
    )

    check(
        "existing_corpus_hash_rejected",
        lambda:
            rejected(
                "corpus_duplicate.pdf",
                valid,
                original_hash_manager
            )
    )

    check(
        "invalid_extension_rejected",
        lambda:
            rejected(
                "sample.txt",
                valid
            )
    )

    check(
        "unsafe_filename_rejected",
        lambda:
            rejected(
                "../sample.pdf",
                valid
            )
    )

    check(
        "invalid_signature_rejected",
        lambda:
            rejected(
                "fake.pdf",
                b"Not a PDF document"
            )
    )

    check(
        "malformed_pdf_rejected",
        lambda:
            rejected(
                "malformed.pdf",
                b"%PDF-1.7\ninvalid"
            )
    )

    check(
        "empty_file_rejected",
        lambda:
            rejected(
                "empty.pdf",
                b""
            )
    )

    check(
        "oversized_pdf_rejected",
        lambda:
            rejected(
                "large.pdf",
                b"%PDF-" + b"x" * MAX_BYTES
            )
    )

    check(
        "encrypted_pdf_rejected",
        lambda:
            rejected(
                "encrypted.pdf",
                create_sample_pdf(
                    "Encrypted fixture",
                    encrypted=True
                )
            )
    )

    check(
        "page_limit_enforced",
        lambda:
            rejected(
                "too_many_pages.pdf",
                create_sample_pdf(
                    "",
                    pages=MAX_PAGES + 1
                )
            )
    )

    def check_blank():

        blank = manager.process(
            "blank_page.pdf",
            create_sample_pdf("")
        )

        return (
            blank["native_text_pages"] == 0
            and blank["status"]
            == "VALIDATED_OCR_REVIEW_REQUIRED"
        )

    check(
        "missing_native_text_flagged",
        check_blank
    )

    return results


def app_main(run):

    import streamlit as st

    run = Path(run)

    st.set_page_config(
        page_title="CiteVeyra AI - Upload",
        page_icon="📄",
        layout="wide"
    )

    st.markdown(
        """
        <style>
        .stApp {
            background:#091321;
            color:#e2e8f0;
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

        div.stButton > button {
            background:#0e7490;
            color:white;
            border-radius:9px;
            font-weight:600;
        }

        .brand {
            color:#67e8f9;
            font-size:40px;
            font-weight:800;
        }
        </style>

        <div class="brand">
            CiteVeyra AI
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Beyond documents. Grounded in evidence."
    )

    st.header("Upload your PDF documents")

    st.info(
        "PDF only | Maximum 10 MB and 100 pages | "
        "Existing corpus remains unchanged."
    )

    known_hashes = read_json(
        run / "original_corpus_hashes.json"
    )

    manager = PDFUploadManager(
        STORAGE,
        known_hashes
    )

    uploaded = st.file_uploader(
        "Select a PDF document",
        type=["pdf"],
        accept_multiple_files=False
    )

    if uploaded is not None:

        st.write(
            "Selected file:",
            uploaded.name
        )

        st.caption(
            f"File size: {uploaded.size:,} bytes"
        )

        if st.button("Validate and extract PDF"):

            st.session_state.pop(
                "upload_result",
                None
            )

            try:

                with st.spinner(
                    "Validating and extracting document..."
                ):

                    manifest = manager.process(
                        uploaded.name,
                        uploaded.getvalue()
                    )

                event = {
                    "event": "user_pdf_upload_saved",
                    "document_id":
                        manifest["document_id"],
                    "sha256": manifest["sha256"],
                    "timestamp":
                        datetime.now().astimezone().isoformat()
                }

                with open(
                    run / "upload_events.jsonl",
                    "a",
                    encoding="utf-8"
                ) as file:

                    file.write(
                        json.dumps(event) + "\n"
                    )

                st.session_state.upload_result = (
                    manifest
                )

            except UploadRejected as error:

                st.warning(str(error))

            except Exception:

                st.error(
                    "Document storage failed."
                )

    result = st.session_state.get(
        "upload_result"
    )

    if result:

        if result["status"] == "VALIDATED_NATIVE_TEXT":

            st.success(
                "PDF validated and stored successfully"
            )

        else:

            st.warning(
                "PDF stored. Some or all pages "
                "require OCR review."
            )

        st.subheader(
            result["original_filename"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "PDF pages",
            result["page_count"]
        )

        col2.metric(
            "Native text pages",
            result["native_text_pages"]
        )

        col3.metric(
            "Extracted characters",
            f"{result['extracted_characters']:,}"
        )

        st.subheader(
            "Document metadata"
        )

        st.json(result)

        directory = Path(
            result["storage_location"]
        )

        pages = read_json(
            directory / "extracted_pages.json"
        )

        st.subheader(
            "Extracted text preview"
        )

        for page in pages[:5]:

            with st.expander(
                f"PDF page {page['page_number']}",
                expanded=page["page_number"] == 1
            ):

                st.text(
                    page["text"]
                    or "No native text available."
                )

        st.download_button(
            "Download extracted text",
            data=(
                directory / "extracted_text.txt"
            ).read_bytes(),
            file_name="extracted_text.txt",
            mime="text/plain"
        )

        st.info(
            "Validated upload is not yet indexed "
            "into the RAG retrieval system."
        )

    st.divider()

    st.subheader(
        "Validated user documents"
    )

    documents = []

    for folder in STORAGE.iterdir():

        if not folder.is_dir():

            continue

        manifest = folder / "metadata.json"

        if not manifest.is_file():

            continue

        record = read_json(manifest)

        documents.append({
            "Document ID":
                record["document_id"],
            "Filename":
                record["original_filename"],
            "Pages":
                record["page_count"],
            "Status":
                record["status"]
        })

    if documents:

        st.dataframe(
            documents,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.caption(
            "No validated user documents yet."
        )


def launch():

    started = time.perf_counter()

    print("=" * 60)
    print(PROJECT.upper())
    print("STEP 50 - DYNAMIC PDF UPLOAD")
    print("=" * 60)

    run = OUTPUT / f"run_{timestamp()}"

    run.mkdir(
        parents=True,
        exist_ok=False
    )

    rows, vectors, documents, model_path, tracked = (
        load_corpus()
    )

    known_hashes = sorted({
        row["source_sha256"].lower()
        for row in rows
    })

    save_json(
        run / "original_corpus_hashes.json",
        known_hashes
    )

    tests = controlled_tests(run)

    summary = {
        "project": PROJECT,
        "step": STEP,
        "original_documents": len(documents),
        "original_indexed_chunks": len(rows),
        "original_corpus_hashes": len(known_hashes),
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests": tests,
        "max_upload_bytes": MAX_BYTES,
        "max_pdf_pages": MAX_PAGES,
        "new_document_storage":
            str(STORAGE),
        "existing_index_modified": False,
        "ocr_enabled": False,
        "uploaded_documents_indexed": False,
        "public_network_exposure": False,
        "frontend_http_health_verified": False,
        "user_uploads_verified": 0,
        "stage_passed": False,
        "status": "UPLOAD_REVIEW_PENDING"
    }

    if not all(tests.values()):

        summary["status"] = "REVIEW_REQUIRED"

        save_json(
            run / "upload_summary.json",
            summary
        )

        print(
            json.dumps(summary, indent=2)
        )

        return

    sample = create_sample_pdf(
        f"User upload demonstration {timestamp()}"
    )

    sample_path = (
        run / "sample_upload.pdf"
    )

    sample_path.write_bytes(sample)

    print("\nTest PDF available at:")
    print(sample_path)

    port = available_port()

    address = (
        f"http://127.0.0.1:{port}"
    )

    process = None

    with open(
        run / "upload_frontend.log",
        "w",
        encoding="utf-8"
    ) as log:

        try:

            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(Path(__file__).resolve()),
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    str(port),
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
                    "--run",
                    str(run)
                ],
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT
            )

            wait_for_frontend(
                process,
                address
            )

            summary[
                "frontend_http_health_verified"
            ] = True

            summary["frontend_url"] = address

            save_json(
                run / "upload_summary.json",
                summary
            )

            print(
                "\nPDF upload application:",
                address
            )

            print(
                "\nUpload the sample PDF or your "
                "own new PDF using the browser."
            )

            print(
                "Press Ctrl+C after upload succeeds."
            )

            webbrowser.open(address)

            while process.poll() is None:

                time.sleep(1)

            raise RuntimeError(
                "Upload frontend stopped unexpectedly"
            )

        except KeyboardInterrupt:

            print(
                "\nStopping upload frontend..."
            )

        except Exception as error:

            summary["error"] = str(error)

        finally:

            stop_process(process)

            verified = set()

            events_path = (
                run / "upload_events.jsonl"
            )

            if events_path.is_file():

                for line in events_path.read_text(
                    encoding="utf-8"
                ).splitlines():

                    event = json.loads(line)

                    digest = event["sha256"]

                    if (
                        len(digest) != 64
                        or any(
                            c not in "0123456789abcdef"
                            for c in digest
                        )
                    ):

                        continue

                    directory = STORAGE / digest

                    original = (
                        directory / "original.pdf"
                    )

                    metadata_path = (
                        directory / "metadata.json"
                    )

                    extracted_path = (
                        directory / "extracted_pages.json"
                    )

                    if not all([
                        original.is_file(),
                        metadata_path.is_file(),
                        extracted_path.is_file()
                    ]):

                        continue

                    metadata = read_json(
                        metadata_path
                    )

                    pages = read_json(
                        extracted_path
                    )

                    if (
                        sha256_bytes(
                            original.read_bytes()
                        ) == digest
                        and metadata["sha256"] == digest
                        and metadata["document_id"]
                        == event["document_id"]
                        and len(pages)
                        == metadata["page_count"]
                        and digest not in known_hashes
                    ):

                        verified.add(digest)

            summary["user_uploads_verified"] = (
                len(verified)
            )

            summary["frontend_stopped"] = (
                process is None
                or process.poll() is not None
            )

            stage_passed = (
                all(tests.values())
                and summary[
                    "frontend_http_health_verified"
                ]
                and bool(verified)
                and summary["frontend_stopped"]
                and "error" not in summary
            )

            summary["stage_passed"] = stage_passed

            summary["status"] = (
                "DYNAMIC_PDF_UPLOAD_IMPLEMENTATION_PASSED"
                if stage_passed
                else "REVIEW_REQUIRED"
            )

            summary["processing_seconds"] = round(
                time.perf_counter() - started,
                2
            )

            save_json(
                run / "upload_summary.json",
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

        app_main(args.run)

    else:

        launch()


if __name__ == "__main__":

    main()
