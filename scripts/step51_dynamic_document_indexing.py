
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import hashlib
import html
import json
import re
import time
import webbrowser

from datetime import datetime
from pathlib import Path

import fitz
import numpy as np

from sentence_transformers import SentenceTransformer

from step27_multi_document_qa import load_corpus

from step45_prompt_injection_protection import (
    detect_injection
)


ROOT = Path(__file__).resolve().parents[1]

UPLOADS = (
    ROOT / "data" / "user_uploads" / "validated"
)

PRIVATE_INDEX = (
    ROOT / "data" / "user_uploads" / "indexes"
)

OUTPUT = (
    ROOT / "outputs" / "dynamic_document_indexing"
)

PROJECT = "CiteVeyra AI"
STEP = 51

CHUNK_WORDS = 100
OVERLAP_WORDS = 20
EXPECTED_DIMENSION = 384


def timestamp():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def sha256_bytes(data):

    return hashlib.sha256(data).hexdigest()


def sha256_text(text):

    return sha256_bytes(
        text.encode("utf-8")
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1048576),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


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


def save_jsonl(path, records):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )


def make_chunks(
    text,
    chunk_words=CHUNK_WORDS,
    overlap_words=OVERLAP_WORDS,
    token_counter=None,
    max_tokens=None
):

    if (
        chunk_words < 1
        or overlap_words < 0
        or overlap_words >= chunk_words
    ):

        raise ValueError(
            "Invalid chunk configuration"
        )

    words = list(
        re.finditer(r"\S+", text)
    )

    if not words:

        return []

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_words,
            len(words)
        )

        while True:

            start_char = words[start].start()

            end_char = words[end - 1].end()

            quote = text[
                start_char:end_char
            ]

            if token_counter is None:

                break

            if (
                token_counter(quote)
                <= max_tokens
            ):

                break

            end -= 1

            if end <= start:

                raise ValueError(
                    "A source word exceeds model token limit"
                )

        chunks.append({
            "text": quote,
            "start_char": start_char,
            "end_char_exclusive": end_char,
            "word_start": start,
            "word_end_exclusive": end,
            "words": end - start
        })

        if end == len(words):

            break

        start = max(
            start + 1,
            end - overlap_words
        )

    return chunks


def controlled_tests():

    sample = " ".join(
        f"word{i}"
        for i in range(250)
    )

    chunks = make_chunks(sample)

    tests = {
        "empty_text_handled":
            make_chunks("") == [],

        "whitespace_text_handled":
            make_chunks("   \n ") == [],

        "multiple_chunks_created":
            len(chunks) > 1,

        "exact_character_offsets":
            all(
                sample[
                    item["start_char"]:
                    item["end_char_exclusive"]
                ] == item["text"]

                for item in chunks
            ),

        "chunk_word_limit":
            all(
                item["words"]
                <= CHUNK_WORDS

                for item in chunks
            ),

        "overlap_verified":
            (
                chunks[0]["word_end_exclusive"]
                - chunks[1]["word_start"]
            ) == OVERLAP_WORDS,

        "final_word_preserved":
            chunks[-1]["word_end_exclusive"]
            == 250,

        "deterministic_chunking":
            chunks == make_chunks(sample),

        "sha256_stable":
            sha256_text(sample)
            == sha256_text(sample),

        "sha256_detects_changes":
            sha256_text(sample)
            != sha256_text(sample + " changed")
    }

    for name, passed in tests.items():

        print(
            f"{'PASS' if passed else 'FAIL'}"
            f" - {name}"
        )

    if not all(tests.values()):

        raise RuntimeError(
            "Controlled tests failed"
        )

    return tests


def load_uploaded_document(directory):

    metadata = read_json(
        directory / "metadata.json"
    )

    saved_pages = read_json(
        directory / "extracted_pages.json"
    )

    original = (
        directory / "original.pdf"
    )

    digest = sha256_file(original)

    if digest != directory.name:

        raise RuntimeError(
            "Upload directory hash mismatch"
        )

    if digest != metadata["sha256"]:

        raise RuntimeError(
            "Uploaded PDF hash mismatch"
        )

    if metadata["document_id"] != (
        f"USR_{digest[:16]}"
    ):

        raise RuntimeError(
            "Document identifier mismatch"
        )

    verified_pages = []

    with fitz.open(original) as document:

        if document.needs_pass:

            raise RuntimeError(
                "Password-protected source"
            )

        if (
            document.page_count
            != metadata["page_count"]
            or document.page_count
            != len(saved_pages)
        ):

            raise RuntimeError(
                "PDF page count mismatch"
            )

        for index, saved in enumerate(saved_pages):

            page = document.load_page(index)

            extracted = page.get_text("text")

            if (
                saved["page_number"]
                != index + 1
            ):

                raise RuntimeError(
                    "Page identifier mismatch"
                )

            if extracted != saved["text"]:

                raise RuntimeError(
                    "Extracted source text changed"
                )

            verified_pages.append({
                "page_number": index + 1,
                "text": extracted,
                "text_sha256":
                    sha256_text(extracted)
            })

    return (
        metadata,
        verified_pages,
        original
    )


def token_count(model, text):

    encoded = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False
    )

    return len(
        encoded["input_ids"]
    )


class UploadedDocumentIndex:

    def __init__(
        self,
        model,
        chunks,
        vectors
    ):

        self.model = model
        self.chunks = chunks
        self.vectors = vectors

        if len(chunks) != len(vectors):

            raise ValueError(
                "Chunk/vector alignment mismatch"
            )

    def search(
        self,
        query,
        top_k=5,
        document_id=None
    ):

        if not isinstance(query, str):

            raise ValueError(
                "Query must be text"
            )

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty"
            )

        inspection = detect_injection(
            query,
            source="user"
        )

        if not inspection["allowed"]:

            raise ValueError(
                "Query rejected by security policy"
            )

        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]

        similarities = (
            self.vectors @ query_vector
        )

        candidates = []

        for index, chunk in enumerate(
            self.chunks
        ):

            if (
                document_id is not None
                and chunk["document_id"]
                != document_id
            ):

                continue

            candidates.append(index)

        candidates.sort(
            key=lambda index:
                float(similarities[index]),
            reverse=True
        )

        results = []

        for rank, index in enumerate(
            candidates[:top_k],
            start=1
        ):

            source = self.chunks[index]

            results.append({
                "rank": rank,
                "citation_id": f"S{rank}",
                "document_id":
                    source["document_id"],
                "pdf_page":
                    source["pdf_page"],
                "chunk_id":
                    source["chunk_id"],
                "quote":
                    source["text"],
                "source_sha256":
                    source["source_sha256"],
                "start_char":
                    source["start_char"],
                "end_char_exclusive":
                    source["end_char_exclusive"],
                "cosine_similarity":
                    round(
                        float(similarities[index]),
                        6
                    ),
                "exact_source_match": True
            })

        return results


def make_dashboard(
    run,
    summary,
    results
):

    def esc(value):

        return html.escape(
            str(value),
            quote=True
        )

    cards = []

    for result in results:

        cards.append(f"""
        <div class="source">

            <h3>
                {esc(result["citation_id"])}
                |
                {esc(result["document_id"])}
            </h3>

            <p>
                PDF page:
                {esc(result["pdf_page"])}
            </p>

            <p>
                Chunk:
                {esc(result["chunk_id"])}
            </p>

            <p>
                Similarity:
                {esc(result["cosine_similarity"])}
            </p>

            <p class="success">
                Exact source verified
            </p>

        </div>
        """)

    document = f"""
<!DOCTYPE html>
<html lang="en">
<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>CiteVeyra AI | Dynamic Indexing</title>

<style>

body{{
    margin:0;
    background:#091321;
    color:#e2e8f0;
    font-family:Arial,sans-serif;
    line-height:1.6
}}

main{{
    max-width:1100px;
    margin:auto;
    padding:35px 24px
}}

h1{{
    color:#67e8f9;
    font-size:42px;
    margin-bottom:0
}}

h3{{color:#93c5fd}}

.panel{{
    background:#111e31;
    border:1px solid #334155;
    border-radius:16px;
    padding:24px;
    margin:22px 0
}}

.stats{{
    display:grid;
    grid-template-columns:
        repeat(auto-fit,minmax(160px,1fr));
    gap:14px
}}

.metric{{
    background:#172b45;
    border-radius:12px;
    padding:20px
}}

.metric b{{
    display:block;
    font-size:30px;
    color:#67e8f9
}}

.source{{
    padding:18px;
    margin:14px 0;
    border:1px solid #334155;
    border-radius:10px
}}

.success{{color:#4ade80}}

pre{{
    white-space:pre-wrap;
    overflow-wrap:anywhere
}}

</style>

</head>

<body>
<main>

<h1>CiteVeyra AI</h1>

<h2>Dynamic Document Indexing</h2>

<p>Beyond documents. Grounded in evidence.</p>

<div class="panel">

    <h3>{esc(summary["status"])}</h3>

    <div class="stats">

        <div class="metric">
            Uploaded PDFs
            <b>{summary["uploaded_documents"]}</b>
        </div>

        <div class="metric">
            Indexed user chunks
            <b>{summary["new_indexed_chunks"]}</b>
        </div>

        <div class="metric">
            Embedding dimension
            <b>{summary["embedding_dimension"]}</b>
        </div>

        <div class="metric">
            Retrieved sources
            <b>{len(results)}</b>
        </div>

    </div>

</div>

<div class="panel">

    <h2>Private retrieval demonstration</h2>

    <p>
        Source excerpts are stored only in the
        private document index to avoid exposing
        personal information in this report.
    </p>

    {''.join(cards)}

</div>

<div class="panel">

    <h2>Execution Summary</h2>

    <pre>
{esc(json.dumps(summary, indent=2))}
    </pre>

</div>

</main>
</body>
</html>
"""

    dashboard = run / "indexing_dashboard.html"

    dashboard.write_text(
        document,
        encoding="utf-8"
    )

    return dashboard


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default="technical skills and work experience"
    )

    args = parser.parse_args()

    started = time.perf_counter()

    print("=" * 60)
    print(PROJECT.upper())
    print("STEP 51 - DYNAMIC DOCUMENT INDEXING")
    print("=" * 60)

    tests = controlled_tests()

    rows, original_vectors, documents, model_path, tracked = (
        load_corpus()
    )

    original_hashes = {
        row["source_sha256"].lower()
        for row in rows
    }

    if not UPLOADS.is_dir():

        raise RuntimeError(
            "No validated user uploads found"
        )

    directories = [

        path
        for path in sorted(
            UPLOADS.iterdir()
        )

        if path.is_dir()
        and re.fullmatch(
            r"[0-9a-f]{64}",
            path.name
        )
        and (
            path / "metadata.json"
        ).is_file()
    ]

    if not directories:

        raise RuntimeError(
            "Complete Step 50 first"
        )

    print(
        "\nLoading existing local embedding model..."
    )

    model = SentenceTransformer(
        str(model_path),
        local_files_only=True
    )

    embedding_dimension = (
        model.get_sentence_embedding_dimension()
    )

    if embedding_dimension != EXPECTED_DIMENSION:

        raise RuntimeError(
            "Unexpected embedding dimension"
        )

    max_tokens = int(
        model.max_seq_length
    )

    chunks = []

    verified_documents = []

    quarantined_chunks = 0

    ocr_pending_pages = 0

    source_text_lookup = {}

    original_upload_hashes = {}

    for directory in directories:

        metadata, pages, original = (
            load_uploaded_document(
                directory
            )
        )

        digest = metadata["sha256"]

        if digest in original_hashes:

            raise RuntimeError(
                "Duplicate original corpus document"
            )

        original_upload_hashes[
            str(original)
        ] = digest

        verified_documents.append(
            metadata["document_id"]
        )

        for page in pages:

            text = page["text"]

            if not text.strip():

                ocr_pending_pages += 1

                continue

            lookup_key = (
                metadata["document_id"],
                page["page_number"]
            )

            source_text_lookup[
                lookup_key
            ] = text

            page_chunks = make_chunks(
                text,
                token_counter=lambda value:
                    token_count(model, value),
                max_tokens=max_tokens
            )

            for index, item in enumerate(
                page_chunks,
                start=1
            ):

                inspection = detect_injection(
                    item["text"],
                    source="document"
                )

                if not inspection["allowed"]:

                    quarantined_chunks += 1
                    continue

                chunk_id = (
                    f"{metadata['document_id']}"
                    f"_P{page['page_number']:04d}"
                    f"_C{index:04d}"
                )

                chunks.append({
                    **item,
                    "document_id":
                        metadata["document_id"],
                    "chunk_id": chunk_id,
                    "pdf_page":
                        page["page_number"],
                    "source_sha256":
                        digest,
                    "page_text_sha256":
                        page["text_sha256"],
                    "text_sha256":
                        sha256_text(item["text"]),
                    "embedding_row":
                        len(chunks)
                })

        print(
            "Verified upload:",
            metadata["document_id"]
        )

    if not chunks:

        raise RuntimeError(
            "No eligible native-text chunks available"
        )

    exact_offsets = all(

        source_text_lookup[
            (
                chunk["document_id"],
                chunk["pdf_page"]
            )
        ][
            chunk["start_char"]:
            chunk["end_char_exclusive"]
        ] == chunk["text"]

        for chunk in chunks
    )

    token_limits_verified = all(
        token_count(
            model,
            chunk["text"]
        ) <= max_tokens
        for chunk in chunks
    )

    unique_chunk_ids = (
        len({
            chunk["chunk_id"]
            for chunk in chunks
        })
        == len(chunks)
    )

    print(
        "\nGenerating embeddings for uploaded documents..."
    )

    vectors = model.encode(
        [
            chunk["text"]
            for chunk in chunks
        ],
        batch_size=8,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    shape_verified = (
        vectors.shape
        == (
            len(chunks),
            EXPECTED_DIMENSION
        )
    )

    finite_vectors = bool(
        np.isfinite(vectors).all()
    )

    normalized_vectors = bool(
        np.allclose(
            np.linalg.norm(
                vectors,
                axis=1
            ),
            1.0,
            atol=1e-4
        )
    )

    run_id = f"run_{timestamp()}"

    private_run = (
        PRIVATE_INDEX / run_id
    )

    private_run.mkdir(
        parents=True,
        exist_ok=False
    )

    chunks_path = (
        private_run / "user_chunks.jsonl"
    )

    vectors_path = (
        private_run / "user_embeddings.npy"
    )

    save_jsonl(
        chunks_path,
        chunks
    )

    np.save(
        vectors_path,
        vectors,
        allow_pickle=False
    )

    restored_vectors = np.load(
        vectors_path,
        allow_pickle=False
    )

    restored_chunks = [

        json.loads(line)

        for line in chunks_path.read_text(
            encoding="utf-8"
        ).splitlines()

        if line.strip()
    ]

    persistence_verified = (
        np.array_equal(
            vectors,
            restored_vectors
        )
        and restored_chunks == chunks
    )

    index = UploadedDocumentIndex(
        model,
        restored_chunks,
        restored_vectors
    )

    results = index.search(
        args.query,
        top_k=5
    )

    exact_retrieved_sources = all(

        source_text_lookup[
            (
                item["document_id"],
                item["pdf_page"]
            )
        ][
            item["start_char"]:
            item["end_char_exclusive"]
        ] == item["quote"]

        for item in results
    )

    uploaded_pdfs_preserved = all(

        sha256_file(path) == digest

        for path, digest in (
            original_upload_hashes.items()
        )
    )

    stage_passed = all([
        exact_offsets,
        token_limits_verified,
        unique_chunk_ids,
        shape_verified,
        finite_vectors,
        normalized_vectors,
        persistence_verified,
        exact_retrieved_sources,
        bool(results),
        uploaded_pdfs_preserved,
        len(rows) == 10442,
        len(documents) == 15
    ])

    manifest = {
        "project": PROJECT,
        "step": STEP,
        "index_id": run_id,
        "document_ids":
            verified_documents,
        "chunks": len(chunks),
        "embedding_dimension":
            EXPECTED_DIMENSION,
        "embedding_model_path":
            str(model_path),
        "chunk_artifact_sha256":
            sha256_file(chunks_path),
        "vector_artifact_sha256":
            sha256_file(vectors_path),
        "private_user_index": True,
        "stage_passed": stage_passed
    }

    save_json(
        private_run / "index_manifest.json",
        manifest
    )

    save_json(
        private_run / "private_search_results.json",
        {
            "query": args.query,
            "results": results,
            "semantic_relevance_verified":
                False
        }
    )

    run = OUTPUT / run_id

    run.mkdir(
        parents=True,
        exist_ok=False
    )

    summary = {
        "project": PROJECT,
        "step": STEP,
        "original_documents":
            len(documents),
        "original_indexed_chunks":
            len(rows),
        "uploaded_documents":
            len(verified_documents),
        "new_indexed_chunks":
            len(chunks),
        "new_embeddings_generated":
            len(vectors),
        "embedding_dimension":
            EXPECTED_DIMENSION,
        "embedding_shape":
            list(vectors.shape),
        "chunk_word_limit":
            CHUNK_WORDS,
        "chunk_overlap_words":
            OVERLAP_WORDS,
        "model_token_limit":
            max_tokens,
        "controlled_tests_passed":
            sum(tests.values()),
        "controlled_tests": tests,
        "exact_chunk_offsets_verified":
            exact_offsets,
        "unique_chunk_ids_verified":
            unique_chunk_ids,
        "embedding_token_limits_verified":
            token_limits_verified,
        "embedding_shape_verified":
            shape_verified,
        "finite_vectors_verified":
            finite_vectors,
        "normalized_vectors_verified":
            normalized_vectors,
        "index_persistence_verified":
            persistence_verified,
        "quarantined_chunks":
            quarantined_chunks,
        "ocr_pending_pages":
            ocr_pending_pages,
        "retrieved_user_sources":
            len(results),
        "exact_retrieved_sources_verified":
            exact_retrieved_sources,
        "uploaded_pdfs_preserved":
            uploaded_pdfs_preserved,
        "original_corpus_embeddings_regenerated":
            False,
        "original_index_modified":
            False,
        "new_model_download_requested":
            False,
        "offline_model_loading":
            True,
        "private_user_index_created":
            True,
        "private_index_location":
            str(private_run),
        "user_text_exposed_in_dashboard":
            False,
        "main_backend_integrated":
            False,
        "llm_generation_used":
            False,
        "independent_retrieval_accuracy_evaluated":
            False,
        "heldout_questions_used":
            0,
        "stage_passed":
            stage_passed,
        "status": (
            "DYNAMIC_DOCUMENT_INDEXING_IMPLEMENTATION_PASSED"
            if stage_passed
            else "REVIEW_REQUIRED"
        ),
        "processing_seconds":
            round(
                time.perf_counter() - started,
                2
            )
    }

    save_json(
        run / "indexing_summary.json",
        summary
    )

    dashboard = make_dashboard(
        run,
        summary,
        results
    )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(
        "\nPrivate index saved:",
        private_run
    )

    print(
        "\nOutputs saved:",
        run
    )

    print(summary["status"])

    webbrowser.open(
        dashboard.resolve().as_uri()
    )

    if not stage_passed:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
