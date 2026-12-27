
import argparse
import csv
import hashlib
import html
import json
import math
import re
import sys
import time
import unicodedata

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

OUTPUT_ROOT = OUTPUTS / "multi_document_qa"

VECTOR_SUMMARY = (
    OUTPUTS / "vector_database"
    / "run_20261225_151750_675402"
    / "vector_database_summary.json"
)

ADVANCED_SUMMARY = (
    OUTPUTS / "advanced_rag"
    / "run_20261225_194630_284842"
    / "advanced_rag_summary.json"
)

FROZEN = (
    OUTPUTS / "evaluation_dataset"
    / "run_20261225_154308_763244"
    / "frozen_20261225_155358_638970"
)

DOCUMENT_MANIFEST = (
    OUTPUTS / "document_validation"
    / "validated_documents.csv"
)

RERANKER_REVISION = (
    "fbf9045f293a58fa68636213c5e0cb8a2de5d45e"
)

RERANKER_PATH = (
    ROOT / "models"
    / "ms-marco-MiniLM-L6-v2"
    / RERANKER_REVISION
)

EXPECTED_DOCUMENTS = 15
EXPECTED_CHUNKS = 10442
DIMENSION = 384

GLOBAL_CANDIDATES = 30
PER_DOCUMENT_CANDIDATES = 2

RRF_CONSTANT = 60

WINDOW_WORDS = 80
WINDOW_OVERLAP = 20

MAX_DOCUMENTS = 3
MAX_QUOTES_PER_DOCUMENT = 2

MIN_RELEVANCE_LOGIT = 0.0

BM25_K1 = 1.5
BM25_B = 0.75

TOKEN_PATTERN = re.compile(
    r"[^\W_]+",
    re.UNICODE
)


# ============================================================
# GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def read_jsonl(path):

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def save_json(path, obj):

    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=True,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def save_jsonl(path, rows):

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=True,
                    allow_nan=False
                ) + "\n"
            )


def save_csv(path, rows, fields=None):

    if fields is None:

        fields = list(dict.fromkeys(
            key

            for row in rows

            for key in row
        ))

    require(
        bool(fields),
        f"CSV fields missing: {path.name}"
    )

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def sha_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def sha_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def project_path(value):

    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def esc(value):

    return html.escape(
        str(value),
        quote=True
    )


def pct(a, b):

    if not b:
        return None

    return round(
        100 * a / b,
        4
    )


def unique_lookup(rows, field):

    result = {}

    for row in rows:

        key = row[field]

        require(
            key not in result,
            f"Duplicate {field}: {key}"
        )

        result[key] = row

    return result


# ============================================================
# VERIFY PREVIOUS STEP
# ============================================================

def find_step26():

    base = (
        OUTPUTS / "rag_architecture_comparison"
    )

    for folder in sorted(
        base.glob("run_*"),
        reverse=True
    ):

        path = (
            folder / "rag_comparison_summary.json"
        )

        if not path.is_file():
            continue

        summary = read_json(path)

        if (
            summary.get("step") == 26
            and summary.get("stage_passed") is True
            and summary.get("heldout_questions_used") == 0
        ):

            return path

    raise RuntimeError(
        "Successful Step 26 comparison required"
    )


# ============================================================
# LOAD FROZEN DEVELOPMENT QUESTIONS
# ============================================================

def load_questions():

    summary_path = (
        FROZEN / "evaluation_summary.json"
    )

    development_path = (
        FROZEN / "development.jsonl"
    )

    summary = read_json(summary_path)

    require(
        summary["stage_passed"] is True,
        "Evaluation dataset not finalized"
    )

    require(
        sha_file(development_path)
        == summary["files"]["development.jsonl"],
        "Development dataset hash mismatch"
    )

    rows = read_jsonl(
        development_path
    )

    require(
        len(rows) == 8,
        "Unexpected development dataset size"
    )

    unique_lookup(
        rows,
        "question_id"
    )

    selected = []

    for row in rows:

        require(
            row["split"] == "dev",
            "Non-development question detected"
        )

        if row["category"] == "multi_document":

            require(
                row["answerable"] is True,
                "Invalid multi-document label"
            )

            selected.append(row)

    require(
        len(selected) == 2,
        "Expected two multi-document development questions"
    )

    return (
        selected,
        [summary_path, development_path]
    )


# ============================================================
# LOAD INDEXED CORPUS AND VECTORS
# ============================================================

def load_corpus():

    summary = read_json(
        VECTOR_SUMMARY
    )

    require(
        summary["stage_passed"] is True,
        "Vector database gate failed"
    )

    manifest_path = project_path(
        summary["index_manifest"]
    )

    require(
        sha_file(manifest_path)
        == summary["index_manifest_sha256"],
        "Index manifest hash mismatch"
    )

    manifest = read_json(
        manifest_path
    )

    entries = [

        row

        for row in manifest["indexes"]

        if row["index_id"]
        == "minilm_fixed_words"
    ]

    require(
        len(entries) == 1,
        "Fixed-size MiniLM index missing"
    )

    entry = entries[0]

    metadata_path = project_path(
        entry["metadata_path"]
    )

    vectors_path = project_path(
        entry["source_vector_path"]
    )

    model_path = project_path(
        entry["model_snapshot_path"]
    )

    weights_path = (
        model_path / "model.safetensors"
    )

    require(
        sha_file(metadata_path)
        == entry["metadata_sha256"],
        "Metadata hash mismatch"
    )

    require(
        sha_file(vectors_path)
        == entry["source_vector_sha256"],
        "Embedding vector hash mismatch"
    )

    require(
        sha_file(weights_path)
        == entry["model_weights_sha256"],
        "Embedding model weight mismatch"
    )

    metadata = read_jsonl(
        metadata_path
    )

    vectors = np.load(
        vectors_path,
        allow_pickle=False
    )

    require(
        len(metadata) == EXPECTED_CHUNKS,
        "Unexpected indexed chunk count"
    )

    require(
        vectors.shape == (
            EXPECTED_CHUNKS,
            DIMENSION
        ),
        "Invalid embedding matrix shape"
    )

    require(
        np.isfinite(vectors).all(),
        "Nonfinite corpus vectors"
    )

    require(
        np.allclose(
            np.linalg.norm(vectors, axis=1),
            1.0,
            atol=0.0001
        ),
        "Corpus vector normalization mismatch"
    )

    unique_lookup(
        metadata,
        "chunk_id"
    )

    documents = defaultdict(list)

    for i, row in enumerate(metadata):

        require(
            row["embedding_row"] == i,
            "Embedding row alignment mismatch"
        )

        require(
            sha_text(row["text"])
            == row["text_sha256"],
            "Chunk text hash mismatch"
        )

        require(
            row["evidence_type"]
            == "native_text_candidate",
            "Unexpected evidence source"
        )

        require(
            row["ocr_evidence_enabled"] is False
            and row["table_cell_evidence_enabled"]
            is False,
            "Ineligible corpus evidence"
        )

        documents[row["document_id"]].append(i)

    require(
        len(documents) == EXPECTED_DOCUMENTS,
        "Unexpected document coverage"
    )

    tracked = [

        VECTOR_SUMMARY,

        manifest_path,

        metadata_path,

        vectors_path,

        weights_path
    ]

    return (
        metadata,
        vectors,
        documents,
        model_path,
        tracked
    )


# ============================================================
# VERIFY ORIGINAL DOCUMENTS
# ============================================================

def load_documents():

    result = {}

    for row in read_csv(DOCUMENT_MANIFEST):

        document_id = row["document_id"]

        require(
            document_id not in result,
            "Duplicate source document"
        )

        path = project_path(
            row["validated_path"]
        )

        digest = sha_file(path)

        require(
            digest.lower()
            == row["sha256"].lower(),
            f"Original PDF changed: {document_id}"
        )

        result[document_id] = {

            "path": path,

            "sha256": digest,

            "page_count": int(
                row["page_count"]
            )
        }

    require(
        len(result) == EXPECTED_DOCUMENTS,
        "Unexpected source PDF count"
    )

    return result


# ============================================================
# BM25 INDEX
# ============================================================

def tokens(text):

    return TOKEN_PATTERN.findall(
        unicodedata.normalize(
            "NFKC",
            text
        ).casefold()
    )


def build_bm25(metadata):

    postings = defaultdict(list)

    lengths = []

    for i, row in enumerate(metadata):

        counts = Counter(
            tokens(row["text"])
        )

        lengths.append(
            sum(counts.values())
        )

        for term, count in counts.items():

            postings[term].append(
                (i, count)
            )

    lengths = np.asarray(
        lengths,
        dtype=np.float64
    )

    require(
        lengths.mean() > 0,
        "Empty BM25 corpus"
    )

    return {

        "postings": postings,

        "lengths": lengths,

        "average_length": float(
            lengths.mean()
        ),

        "n": len(metadata)
    }


def bm25_scores(index, query):

    scores = np.zeros(
        index["n"],
        dtype=np.float64
    )

    norm = BM25_K1 * (

        1 - BM25_B

        + BM25_B
        * index["lengths"]
        / index["average_length"]
    )

    for term in dict.fromkeys(
        tokens(query)
    ):

        entries = index["postings"].get(
            term,
            []
        )

        if not entries:
            continue

        df = len(entries)

        idf = math.log1p(

            (index["n"] - df + 0.5)

            / (df + 0.5)
        )

        ids = np.asarray(
            [item[0] for item in entries],
            dtype=np.int64
        )

        tf = np.asarray(
            [item[1] for item in entries],
            dtype=np.float64
        )

        scores[ids] += (

            idf
            * tf
            * (BM25_K1 + 1)

            / (tf + norm[ids])
        )

    require(
        np.isfinite(scores).all(),
        "Nonfinite BM25 scores"
    )

    return scores


# ============================================================
# DOCUMENT-AWARE RETRIEVAL
# ============================================================

def stable_rank(scores):

    return np.argsort(
        -scores,
        kind="stable"
    ).tolist()


def rrf_fusion(dense_order, lexical_order):

    scores = defaultdict(float)

    for ranking in (
        dense_order,
        lexical_order
    ):

        for rank, index in enumerate(
            ranking,
            start=1
        ):

            scores[index] += (

                1.0 / (RRF_CONSTANT + rank)
            )

    return scores


def diversified_candidates(
    metadata,
    document_rows,
    dense_scores,
    lexical_scores
):

    dense_order = stable_rank(
        dense_scores
    )

    lexical_order = [

        i

        for i in stable_rank(
            lexical_scores
        )

        if lexical_scores[i] > 0
    ]

    fusion = rrf_fusion(

        dense_order[:GLOBAL_CANDIDATES],

        lexical_order[:GLOBAL_CANDIDATES]
    )

    global_rank = sorted(

        fusion,

        key=lambda i: (
            -fusion[i],
            i
        )
    )

    chosen = set(
        global_rank[:GLOBAL_CANDIDATES]
    )

    # Expand candidates across every document.
    # No reference answers or gold document IDs used.

    for document_id, indices in (
        document_rows.items()
    ):

        dense_local = sorted(

            indices,

            key=lambda i: (
                -float(dense_scores[i]),
                i
            )
        )

        lexical_local = sorted(

            [
                i

                for i in indices

                if lexical_scores[i] > 0
            ],

            key=lambda i: (
                -float(lexical_scores[i]),
                i
            )
        )

        chosen.update(
            dense_local[:PER_DOCUMENT_CANDIDATES]
        )

        chosen.update(
            lexical_local[:PER_DOCUMENT_CANDIDATES]
        )

    result = []

    global_positions = {

        i: rank

        for rank, i in enumerate(
            global_rank,
            start=1
        )
    }

    for i in sorted(chosen):

        row = metadata[i]

        result.append({

            "embedding_row": i,

            "chunk_id": row["chunk_id"],

            "document_id": row["document_id"],

            "title": row["title"],

            "pdf_page": int(
                row["page_number"]
            ),

            "dense_score": float(
                dense_scores[i]
            ),

            "bm25_score": float(
                lexical_scores[i]
            ),

            "global_rrf_rank":
                global_positions.get(i),

            "global_rrf_score": float(
                fusion.get(i, 0.0)
            )
        })

    return result


# ============================================================
# EXACT SOURCE WINDOWS
# ============================================================

def make_windows(text):

    words = list(
        re.finditer(r"\S+", text)
    )

    if len(words) < 5:
        return []

    if len(words) <= WINDOW_WORDS:

        return [

            {

                "quote": text[
                    words[0].start():
                    words[-1].end()
                ],

                "start_char":
                    words[0].start(),

                "end_char_exclusive":
                    words[-1].end(),

                "word_count": len(words)
            }
        ]

    result = []

    stride = (
        WINDOW_WORDS - WINDOW_OVERLAP
    )

    start = 0

    while start < len(words):

        end = min(
            start + WINDOW_WORDS,
            len(words)
        )

        a = words[start].start()

        b = words[end - 1].end()

        result.append({

            "quote": text[a:b],

            "start_char": a,

            "end_char_exclusive": b,

            "word_count": end - start
        })

        if end == len(words):
            break

        start += stride

    return result


def build_windows(candidates, metadata):

    windows = []

    for candidate in candidates:

        row = metadata[
            candidate["embedding_row"]
        ]

        for window in make_windows(
            row["text"]
        ):

            windows.append({

                **candidate,

                **window,

                "source_url":
                    row["source_url"],

                "source_sha256":
                    row["source_sha256"]
            })

    return windows


# ============================================================
# CROSS-ENCODER RERANKER
# ============================================================

def load_models(model_path):

    from sentence_transformers import (
        SentenceTransformer
    )

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )

    advanced = read_json(
        ADVANCED_SUMMARY
    )

    require(
        advanced["stage_passed"] is True,
        "Advanced RAG gate failed"
    )

    require(
        advanced["reranker_revision"]
        == RERANKER_REVISION,
        "Reranker revision mismatch"
    )

    weights = (
        RERANKER_PATH / "model.safetensors"
    )

    require(
        sha_file(weights)
        == advanced["reranker_weights_sha256"],
        "Reranker weights changed"
    )

    encoder = SentenceTransformer(

        str(model_path),

        device="cpu",

        trust_remote_code=False,

        local_files_only=True
    )

    tokenizer = AutoTokenizer.from_pretrained(

        str(RERANKER_PATH),

        local_files_only=True,

        trust_remote_code=False
    )

    reranker = (
        AutoModelForSequenceClassification
        .from_pretrained(

            str(RERANKER_PATH),

            local_files_only=True,

            trust_remote_code=False
        )
    )

    reranker.to("cpu")
    reranker.eval()

    return (
        encoder,
        tokenizer,
        reranker,
        weights
    )


def score_windows(
    question,
    windows,
    tokenizer,
    reranker
):

    import torch

    scored = []

    skipped = 0

    for window in windows:

        ids = tokenizer(

            question,

            window["quote"],

            add_special_tokens=True,

            truncation=False

        )["input_ids"]

        if len(ids) > 512:

            skipped += 1

            continue

        scored.append({

            **window,

            "pair_tokens": len(ids)
        })

    require(
        bool(scored),
        "No token-safe evidence windows"
    )

    with torch.inference_mode():

        for i in range(0, len(scored), 8):

            batch = scored[i:i + 8]

            encoded = tokenizer(

                [question] * len(batch),

                [
                    row["quote"]

                    for row in batch
                ],

                padding=True,

                truncation=False,

                return_tensors="pt"
            )

            require(
                encoded["input_ids"].shape[1] <= 512,
                "Reranker token limit exceeded"
            )

            logits = reranker(
                **encoded
            ).logits

            require(
                tuple(logits.shape)
                == (len(batch), 1),
                "Unexpected reranker output shape"
            )

            scores = (

                logits[:, 0]
                .detach()
                .cpu()
                .tolist()
            )

            for row, score in zip(
                batch,
                scores
            ):

                require(
                    math.isfinite(score),
                    "Nonfinite Cross-Encoder score"
                )

                row["relevance_logit"] = float(
                    score
                )

    scored.sort(

        key=lambda row: (

            -row["relevance_logit"],

            row["embedding_row"],

            row["start_char"]
        )
    )

    for rank, row in enumerate(
        scored,
        start=1
    ):

        row["reranked_position"] = rank

    return scored, skipped


# ============================================================
# SELECT DOCUMENT-DIVERSE EVIDENCE
# ============================================================

def select_evidence(scored):

    groups = defaultdict(list)

    for row in scored:

        if (
            row["relevance_logit"]
            >= MIN_RELEVANCE_LOGIT
        ):

            groups[
                row["document_id"]
            ].append(row)

    document_order = sorted(

        groups,

        key=lambda did: (

            -groups[did][0]["relevance_logit"],

            did
        )
    )

    selected = []

    seen_quotes = set()

    for did in document_order[:MAX_DOCUMENTS]:

        document_quotes = []

        for row in groups[did]:

            if row["quote"] in seen_quotes:
                continue

            # Avoid publishing overlapping windows
            # from the same source chunk.

            overlap = any(

                previous["chunk_id"]
                == row["chunk_id"]

                and row["start_char"]
                < previous["end_char_exclusive"]

                and previous["start_char"]
                < row["end_char_exclusive"]

                for previous in document_quotes
            )

            if overlap:
                continue

            document_quotes.append(row)

            seen_quotes.add(
                row["quote"]
            )

            if len(document_quotes) >= (
                MAX_QUOTES_PER_DOCUMENT
            ):

                break

        selected.extend(
            document_quotes
        )

    if len({
        row["document_id"]
        for row in selected
    }) < 2:

        return []

    return selected


# ============================================================
# SOURCE VERIFICATION AND EXTRACTIVE ANSWER
# ============================================================

def validate_quotes(
    selected,
    metadata,
    documents
):

    citations = []

    for i, item in enumerate(
        selected,
        start=1
    ):

        chunk = metadata[
            item["embedding_row"]
        ]

        a = item["start_char"]

        b = item["end_char_exclusive"]

        require(
            0 <= a < b <= len(chunk["text"]),
            "Invalid evidence offsets"
        )

        require(
            chunk["text"][a:b] == item["quote"],
            "Evidence quotation mismatch"
        )

        require(
            chunk["chunk_id"] == item["chunk_id"]
            and chunk["document_id"]
            == item["document_id"],
            "Citation identity mismatch"
        )

        source = documents[
            chunk["document_id"]
        ]

        require(
            source["sha256"].lower()
            == chunk["source_sha256"].lower(),
            "Source document hash mismatch"
        )

        page = int(
            chunk["page_number"]
        )

        require(
            1 <= page <= source["page_count"],
            "Invalid cited PDF page"
        )

        citations.append({

            **item,

            "source_id": f"S{i}",

            "local_pdf_link": (
                source["path"].as_uri()
                + f"#page={page}"
            ),

            "exact_quote_verified": True
        })

    return citations


def assemble_answer(citations):

    if not citations:

        return {

            "status": "abstain",

            "answer": (
                "Insufficient multi-document evidence."
            ),

            "citations": []
        }

    groups = defaultdict(list)

    for item in citations:

        groups[item["document_id"]].append(
            item
        )

    require(
        len(groups) >= 2,
        "Multi-document answer requires two documents"
    )

    blocks = []

    for group in groups.values():

        title = group[0]["title"]

        parts = [

            f"{item['quote']} [{item['source_id']}]"

            for item in group
        ]

        blocks.append(

            title

            + "\n\n"

            + "\n\n".join(parts)
        )

    return {

        "status": "answered",

        "answer": "\n\n---\n\n".join(blocks),

        "citations": [

            row["source_id"]

            for row in citations
        ]
    }


# ============================================================
# REFERENCE EVALUATION
# Runs only after evidence selection.
# ============================================================

def reference_diagnostics(
    gold_evidence,
    candidates,
    citations,
    metadata
):

    expected_documents = {

        span["document_id"]

        for span in gold_evidence
    }

    candidate_documents = {

        row["document_id"]

        for row in candidates
    }

    selected_documents = {

        row["document_id"]

        for row in citations
    }

    retrieved_spans = 0

    published_spans = 0

    details = []

    for span in gold_evidence:

        def correct_source(row):

            return (

                row["document_id"]
                == span["document_id"]

                and int(row["pdf_page"])
                == int(span["page_number"])

                and row["source_sha256"]
                == span["source_sha256"]
            )

        candidate_hit = False

        for candidate in candidates:

            chunk = metadata[
                candidate["embedding_row"]
            ]

            if (

                candidate["document_id"]
                == span["document_id"]

                and candidate["pdf_page"]
                == span["page_number"]

                and chunk["source_sha256"]
                == span["source_sha256"]

                and span["quote"] in chunk["text"]
            ):

                candidate_hit = True
                break

        quote_hit = any(

            correct_source(row)

            and span["quote"] in row["quote"]

            for row in citations
        )

        retrieved_spans += int(
            candidate_hit
        )

        published_spans += int(
            quote_hit
        )

        details.append({

            "document_id":
                span["document_id"],

            "pdf_page":
                span["page_number"],

            "candidate_span_hit":
                candidate_hit,

            "published_span_hit":
                quote_hit
        })

    return {

        "required_documents":
            len(expected_documents),

        "candidate_required_documents": len(

            expected_documents
            & candidate_documents
        ),

        "selected_required_documents": len(

            expected_documents
            & selected_documents
        ),

        "required_document_coverage_pct": pct(

            len(
                expected_documents
                & selected_documents
            ),

            len(expected_documents)
        ),

        "required_spans":
            len(gold_evidence),

        "candidate_reference_spans":
            retrieved_spans,

        "published_reference_spans":
            published_spans,

        "all_required_documents_selected":

            expected_documents.issubset(
                selected_documents
            ),

        "all_reference_spans_published":

            bool(gold_evidence)

            and published_spans
            == len(gold_evidence),

        "details": details
    }


# ============================================================
# CONTROLLED TESTS
# ============================================================

def controlled_tests():

    checks = {}

    checks["native_unicode_tokens"] = (

        tokens("Secure SOFTWARE-2024")

        == ["secure", "software", "2024"]
    )

    fusion = rrf_fusion(

        [0, 1, 2],

        [1, 0, 3]
    )

    checks["shared_candidates_promoted"] = (

        fusion[0] > fusion[2]

        and fusion[1] > fusion[3]
    )

    text = " ".join(

        f"word{i}"

        for i in range(200)
    )

    windows = make_windows(text)

    checks["exact_window_offsets"] = all(

        text[
            row["start_char"]:
            row["end_char_exclusive"]
        ] == row["quote"]

        for row in windows
    )

    checks["maximum_window_size"] = all(

        row["word_count"] <= WINDOW_WORDS

        for row in windows
    )

    checks["window_end_preserved"] = (

        windows[-1]["quote"]
        .endswith("word199")
    )

    checks["empty_window_rejected"] = (

        make_windows("") == []
    )

    sample = [

        {

            "document_id": "DOC001",

            "chunk_id": "C001",

            "quote": "Relevant evidence from first source.",

            "start_char": 0,

            "end_char_exclusive": 36,

            "relevance_logit": 5.0
        },

        {

            "document_id": "DOC002",

            "chunk_id": "C002",

            "quote": "Relevant evidence from second source.",

            "start_char": 0,

            "end_char_exclusive": 37,

            "relevance_logit": 3.0
        }
    ]

    checks["two_documents_selected"] = (

        len(select_evidence(sample)) == 2
    )

    checks["single_document_abstains"] = (

        select_evidence(sample[:1]) == []
    )

    negative = [

        {

            **row,

            "relevance_logit": -1.0
        }

        for row in sample
    ]

    checks["negative_relevance_rejected"] = (

        select_evidence(negative) == []
    )

    checks["empty_answer_abstains"] = (

        assemble_answer([])["status"]
        == "abstain"
    )

    checks["undefined_percentage_safe"] = (

        pct(0, 0) is None
    )

    toy_bm25 = build_bm25([

        {"text": "security risk management"},

        {"text": "software development testing"}
    ])

    toy_scores = bm25_scores(

        toy_bm25,

        "security risk"
    )

    checks["bm25_relevant_document_higher"] = (

        toy_scores[0] > toy_scores[1]
    )

    print("\nCONTROLLED TESTS")

    for key, passed in checks.items():

        print(

            ("PASS" if passed else "FAIL")

            + " - "

            + key
        )

    require(
        all(checks.values()),
        "Controlled tests failed"
    )

    return {key: bool(value) for key, value in checks.items()}


# ============================================================
# HTML DASHBOARD
# ============================================================

def dashboard(out, records, summary):

    cards = []

    for row in records:

        evidence_blocks = []

        for c in row["citations"]:

            evidence_blocks.append(f"""

            <article class="evidence">

            <span class="badge">
            {esc(c['source_id'])}
            </span>

            <h3>{esc(c['title'])}</h3>

            <p class="muted">
            {esc(c['document_id'])}
            | PDF page {c['pdf_page']}
            | Relevance {c['relevance_logit']:.4f}
            </p>

            <blockquote>
            {esc(c['quote'])}
            </blockquote>

            <p class="success">
            Exact indexed source quotation verified
            </p>

            <a href="{esc(c['local_pdf_link'])}"
               target="_blank">
            Open original PDF page
            </a>

            </article>

            """)

        diagnostic = row[
            "reference_diagnostics"
        ]

        diagnostics_text = esc(

            json.dumps(
                diagnostic,
                indent=2
            )
        )

        answer_text = esc(
            row["answer"]["answer"]
        )

        cards.append(f"""

        <section>

        <span class="badge">
        {esc(row['question_id'])}
        </span>

        <h2>{esc(row['question'])}</h2>

        <p class="muted">

        Status: {esc(row['answer']['status'])}

        | Candidate documents:
        {row['candidate_document_count']}

        | Selected documents:
        {row['selected_document_count']}

        </p>

        <details open>

        <summary>
        Multi-document extractive answer
        </summary>

        <div class="answer">
        {answer_text}
        </div>

        </details>

        <div class="evidence-grid">
        {''.join(evidence_blocks)}
        </div>

        <details>

        <summary>
        Reviewed reference evidence diagnostics
        </summary>

        <pre>{diagnostics_text}</pre>

        </details>

        </section>

        """)

    page = """
<!DOCTYPE html>
<html lang="en">
<head>

<meta charset="utf-8">

<meta name="viewport"
      content="width=device-width,initial-scale=1">

<title>DocuMind AI | Multi-Document QA</title>

<style>

* {box-sizing:border-box}

body {
    margin:0;
    background:#0b1220;
    color:#e2e8f0;
    font-family:Segoe UI,Arial,sans-serif;
    line-height:1.6;
}

header {
    background:#111c30;
    padding:30px;
    border-bottom:1px solid #334155;
}

header h1 {margin:0}

main {
    max-width:1450px;
    margin:auto;
    padding:24px;
}

.metrics {
    display:grid;
    grid-template-columns:
        repeat(auto-fit,minmax(170px,1fr));
    gap:14px;
}

.metric,section {
    padding:22px;
    background:#131f32;
    border:1px solid #2a3a53;
    border-radius:14px;
}

.metric strong {
    font-size:30px;
    display:block;
    color:#5eead4;
}

section {margin-top:22px}

.evidence-grid {
    display:grid;
    grid-template-columns:
        repeat(auto-fit,minmax(300px,1fr));
    gap:16px;
    margin-top:18px;
}

.evidence {
    background:#19283d;
    border:1px solid #34445b;
    padding:18px;
    border-radius:10px;
}

blockquote {
    margin:10px 0;
    padding:15px;
    background:#0b1220;
    border-left:4px solid #2dd4bf;
    white-space:pre-wrap;
}

.answer {
    white-space:pre-wrap;
    padding:16px;
    background:#0b1220;
    border-radius:8px;
}

.badge {
    background:#164e63;
    color:#a5f3fc;
    border-radius:7px;
    padding:5px 12px;
}

.muted {color:#94a3b8}

.success {color:#5eead4}

.warning {color:#fbbf24}

a {color:#67e8f9;text-decoration:none}

a:hover {text-decoration:underline}

summary {cursor:pointer;color:#a5f3fc}

nav {
    display:flex;
    gap:15px;
    flex-wrap:wrap;
}

pre {
    background:#0b1220;
    padding:16px;
    white-space:pre-wrap;
    overflow-wrap:anywhere;
}

</style>

</head>

<body>

<header>

<h1>DocuMind AI | Multi-Document Question Answering</h1>

<p class="muted">
Document-diverse retrieval, source quotations
and clickable PDF page citations.
</p>

<nav>

<a href="multi_document_query_metrics.csv">
Question metrics
</a>

<a href="document_candidate_rankings.csv">
Candidate rankings
</a>

<a href="multi_document_citations.csv">
Citations
</a>

<a href="multi_document_summary.json">
Summary
</a>

</nav>

</header>

<main>

<div class="metrics">

<div class="metric">
Questions
<strong>__QUESTIONS__</strong>
</div>

<div class="metric">
Multi-document responses
<strong>__ANSWERS__</strong>
</div>

<div class="metric">
Verified quotations
<strong>__QUOTES__</strong>
</div>

<div class="metric">
Complete reference document coverage
<strong>__COVERAGE__</strong>
</div>

</div>

<p class="warning">

This experiment returns exact source excerpts from
multiple documents. Document diversity and quotation
identity do not establish complete semantic reasoning.
Reference labels are used only for evaluation.

</p>

__CARDS__

<section>

<h2>Execution summary</h2>

<pre>__SUMMARY__</pre>

</section>

</main>

</body>
</html>
"""

    replacements = {

        "__QUESTIONS__": str(
            summary["processed_questions"]
        ),

        "__ANSWERS__": str(
            summary["multi_document_answers"]
        ),

        "__QUOTES__": str(
            summary["verified_quotes"]
        ),

        "__COVERAGE__": str(
            summary["complete_required_document_pct"]
        ) + "%",

        "__CARDS__": "".join(cards),

        "__SUMMARY__": esc(
            json.dumps(
                summary,
                indent=2
            )
        )
    }

    for key, value in replacements.items():

        page = page.replace(
            key,
            value
        )

    path = (

        out / "multi_document_dashboard.html"
    )

    path.write_text(
        page,
        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    started = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 27 - MULTI-DOCUMENT QUESTION ANSWERING")
    print("=" * 60)

    checks = controlled_tests()

    step26 = find_step26()

    print("\nStep 26 comparison verified")

    questions, dataset_paths = load_questions()

    (
        metadata,
        vectors,
        document_rows,
        model_path,
        corpus_paths
    ) = load_corpus()

    documents = load_documents()

    for row in metadata:

        source = documents[
            row["document_id"]
        ]

        require(
            row["source_sha256"].lower()
            == source["sha256"].lower(),
            "Corpus source identity mismatch"
        )

    print(

        f"\nDocuments: {len(documents)}"

        f" | Chunks: {len(metadata)}"
    )

    tracked_paths = [

        step26,

        DOCUMENT_MANIFEST,

        ADVANCED_SUMMARY,

        *dataset_paths,

        *corpus_paths
    ]

    tracked = {

        path: sha_file(path)

        for path in tracked_paths
    }

    print("\nBuilding native-text BM25 index...")

    lexical_index = build_bm25(
        metadata
    )

    print("\nLoading existing local models...")

    (
        encoder,
        tokenizer,
        reranker,
        reranker_weights
    ) = load_models(
        model_path
    )

    tracked[reranker_weights] = sha_file(
        reranker_weights
    )

    run_id = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    out = OUTPUT_ROOT / run_id

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    records = []

    all_candidates = []

    all_windows = []

    all_citations = []

    query_metrics = []

    for number, gold in enumerate(
        questions,
        start=1
    ):

        qid = gold["question_id"]

        question = gold["question"]

        print(

            f"\n[{number}/{len(questions)}] "

            f"{qid} | {question}"
        )

        query_started = time.perf_counter()

        # Only the natural-language question is used
        # during retrieval and evidence selection.

        query_vector = encoder.encode(

            [question],

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=False

        )[0]

        require(
            query_vector.shape == (DIMENSION,),
            "Query vector dimension mismatch"
        )

        require(
            np.isfinite(query_vector).all(),
            "Nonfinite query vector"
        )

        dense = vectors @ query_vector

        require(
            np.isfinite(dense).all(),
            "Nonfinite dense relevance scores"
        )

        lexical = bm25_scores(

            lexical_index,

            question
        )

        candidates = diversified_candidates(

            metadata,

            document_rows,

            dense,

            lexical
        )

        retrieval_seconds = (

            time.perf_counter()

            - query_started
        )

        print(
            "Candidate chunks:",
            len(candidates)
        )

        candidate_docs = len({

            row["document_id"]

            for row in candidates
        })

        print(
            "Candidate documents:",
            candidate_docs
        )

        reranking_started = (
            time.perf_counter()
        )

        windows = build_windows(

            candidates,

            metadata
        )

        scored, skipped = score_windows(

            question,

            windows,

            tokenizer,

            reranker
        )

        selected = select_evidence(
            scored
        )

        citations = validate_quotes(

            selected,

            metadata,

            documents
        )

        answer = assemble_answer(
            citations
        )

        reranking_seconds = (

            time.perf_counter()

            - reranking_started
        )

        # Gold evidence is used only here:
        # after the answer and citations are finalized.

        diagnostic = reference_diagnostics(

            gold["evidence"],

            candidates,

            citations,

            metadata
        )

        selected_docs = sorted({

            row["document_id"]

            for row in citations
        })

        record = {

            "question_id": qid,

            "question": question,

            "answer": answer,

            "candidate_chunk_count":
                len(candidates),

            "candidate_document_count":
                candidate_docs,

            "scored_evidence_windows":
                len(scored),

            "oversized_windows_skipped":
                skipped,

            "selected_document_count":
                len(selected_docs),

            "selected_documents":
                selected_docs,

            "citations": citations,

            "reference_diagnostics":
                diagnostic,

            "retrieval_seconds": round(
                retrieval_seconds,
                4
            ),

            "reranking_selection_seconds": round(
                reranking_seconds,
                4
            )
        }

        records.append(record)

        all_candidates.extend([

            {
                "question_id": qid,
                **row
            }

            for row in candidates
        ])

        all_windows.extend([

            {
                "question_id": qid,
                **row
            }

            for row in scored
        ])

        all_citations.extend([

            {
                "question_id": qid,
                **row
            }

            for row in citations
        ])

        query_metrics.append({

            "question_id": qid,

            "question": question,

            "status": answer["status"],

            "candidate_chunks": len(candidates),

            "candidate_documents": candidate_docs,

            "scored_windows": len(scored),

            "selected_documents": len(selected_docs),

            "selected_document_ids": ", ".join(
                selected_docs
            ),

            "verified_quotes": len(citations),

            "required_documents":
                diagnostic["required_documents"],

            "selected_required_documents":
                diagnostic[
                    "selected_required_documents"
                ],

            "all_required_documents_selected":
                diagnostic[
                    "all_required_documents_selected"
                ],

            "required_reference_spans":
                diagnostic["required_spans"],

            "candidate_reference_spans":
                diagnostic["candidate_reference_spans"],

            "published_reference_spans":
                diagnostic["published_reference_spans"],

            "all_reference_spans_published":
                diagnostic["all_reference_spans_published"],

            "retrieval_seconds":
                record["retrieval_seconds"],

            "reranking_selection_seconds":
                record["reranking_selection_seconds"]
        })

        print(
            "Answer status:",
            answer["status"]
        )

        print(
            "Selected documents:",
            selected_docs
        )

        print(
            "Exact source quotations:",
            len(citations)
        )

        print(

            "Required documents selected:",

            diagnostic[
                "selected_required_documents"
            ],

            "/",

            diagnostic[
                "required_documents"
            ]
        )

    # ========================================================
    # VERIFY ORIGINAL ARTIFACTS
    # ========================================================

    for path, digest in tracked.items():

        require(
            sha_file(path) == digest,
            f"Original artifact changed: {path}"
        )

    for did, source in documents.items():

        require(
            sha_file(source["path"])
            == source["sha256"],
            f"Original PDF changed: {did}"
        )

    answers = sum(

        row["answer"]["status"] == "answered"

        for row in records
    )

    all_doc_hits = sum(

        row["reference_diagnostics"][
            "all_required_documents_selected"
        ]

        for row in records
    )

    all_span_hits = sum(

        row["reference_diagnostics"][
            "all_reference_spans_published"
        ]

        for row in records
    )

    stage_passed = (

        len(records) == 2

        and answers >= 1

        and all(

            row["selected_document_count"] >= 2

            for row in records

            if row["answer"]["status"] == "answered"
        )

        and bool(all_citations)

        and all(

            row["exact_quote_verified"]

            for row in all_citations
        )
    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    save_jsonl(

        out / "multi_document_results.jsonl",

        records
    )

    save_csv(

        out / "multi_document_query_metrics.csv",

        query_metrics
    )

    save_csv(

        out / "document_candidate_rankings.csv",

        all_candidates
    )

    save_csv(

        out / "evidence_window_rankings.csv",

        all_windows
    )

    save_csv(

        out / "multi_document_citations.csv",

        all_citations,

        fields=[

            "question_id",

            "source_id",

            "document_id",

            "title",

            "pdf_page",

            "chunk_id",

            "embedding_row",

            "dense_score",

            "bm25_score",

            "global_rrf_rank",

            "global_rrf_score",

            "quote",

            "start_char",

            "end_char_exclusive",

            "word_count",

            "source_url",

            "source_sha256",

            "pair_tokens",

            "relevance_logit",

            "reranked_position",

            "local_pdf_link",

            "exact_quote_verified"
        ]
    )

    require(

        read_jsonl(

            out / "multi_document_results.jsonl"

        ) == records,

        "Multi-document result readback mismatch"
    )

    summary = {

        "project": "DocuMind AI",

        "step": 27,

        "documents": len(documents),

        "indexed_chunks": len(metadata),

        "processed_questions": len(records),

        "multi_document_answers": answers,

        "abstained": len(records) - answers,

        "total_candidate_chunks":
            len(all_candidates),

        "total_scored_evidence_windows":
            len(all_windows),

        "verified_quotes":
            len(all_citations),

        "exact_quote_match_pct": (

            100.0

            if all_citations

            else None
        ),

        "complete_required_document_hits":
            all_doc_hits,

        "complete_required_document_pct": pct(

            all_doc_hits,

            len(records)
        ),

        "complete_reference_span_hits":
            all_span_hits,

        "complete_reference_span_pct": pct(

            all_span_hits,

            len(records)
        ),

        "global_retrieval_candidates":
            GLOBAL_CANDIDATES,

        "candidates_per_document_per_method":
            PER_DOCUMENT_CANDIDATES,

        "max_selected_documents":
            MAX_DOCUMENTS,

        "max_quotes_per_document":
            MAX_QUOTES_PER_DOCUMENT,

        "reranker_revision":
            RERANKER_REVISION,

        "minimum_relevance_logit":
            MIN_RELEVANCE_LOGIT,

        "relevance_threshold_calibrated": False,

        "retrieval_strategy": (

            "Dense + BM25 + reciprocal rank fusion "

            "+ per-document candidate expansion "

            "+ Cross-Encoder evidence ranking"
        ),

        "answer_strategy": (

            "Document-grouped exact extractive quotations"
        ),

        "new_llm_generation_calls": 0,

        "new_retrieval_queries": len(records),

        "gold_evidence_used_for_selection": False,

        "reference_answer_used_for_selection": False,

        "heldout_questions_used": 0,

        "original_artifacts_preserved": True,

        "original_pdfs_modified": False,

        "source_quote_offsets_verified": True,

        "semantic_answer_correctness_verified": False,

        "cross_document_reasoning_verified": False,

        "ocr_retrieval_enabled": False,

        "table_cell_retrieval_enabled": False,

        "controlled_tests": checks,

        "stage_passed": stage_passed,

        "status": (

            "MULTI_DOCUMENT_QA_IMPLEMENTATION_PASSED"

            if stage_passed

            else "REVIEW_REQUIRED"
        ),

        "scope": (

            "Development-only multi-document retrieval "

            "and exact source quotation assembly. "

            "Reference coverage is evaluated after selection. "

            "Two development questions are insufficient "

            "to demonstrate general semantic accuracy."
        ),

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    dashboard(

        out,

        records,

        summary
    )

    save_json(

        out / "multi_document_summary.json",

        summary
    )

    print("\n" + "=" * 60)
    print("STEP 27 MULTI-DOCUMENT QA SUMMARY")
    print("=" * 60)

    print(

        json.dumps(

            summary,

            indent=2
        )
    )

    print("\nOutputs saved:", out)

    if stage_passed:

        print("STEP 27 EXECUTION FINISHED")

    else:

        print("STEP 27 REVIEW REQUIRED")

        sys.exit(1)


# ============================================================
# COMMAND LINE ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--self-test",

        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            controlled_tests()

            print(
                "\nALL CONTROLLED TESTS PASSED"
            )

        else:

            main()

    except Exception as exc:

        print(

            "\nSTEP 27 STOPPED:",

            exc,

            file=sys.stderr
        )

        sys.exit(1)
