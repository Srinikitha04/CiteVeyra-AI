import argparse
import csv
import hashlib
import html
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

import step16_vector_database as vector_stage
import step19_llm_integration as llm
import step19d_answer_completeness as verifier
import step19e_final_llm_validation as guard


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

STEP16 = (
    ROOT / "outputs" / "vector_database"
    / "run_20261225_151750_675402"
)

STEP19 = (
    ROOT / "outputs" / "llm_integration_final"
    / "run_20261225_172219_939212"
)

OUTPUT = ROOT / "outputs" / "basic_rag"

INDEX_ID = "minilm_fixed_words"

STRATEGY = "fixed_words"

TOP_K = 5

MAX_CONTEXT_PASSAGES = 3

GENERATION_BYTE_BUDGET = 3000

VERIFICATION_BYTE_BUDGET = 3450

MODEL = "qwen2.5:1.5b"

DIMENSION = 384

EXPECTED_ROWS = 10442

s14 = vector_stage.s14


# ==========================================================
# UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_jsonl(path):

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def save_json(path, data):

    path.write_text(

        json.dumps(

            data,

            indent=2,

            ensure_ascii=False
        ),

        encoding="utf-8"
    )


def byte_size(value):

    return len(

        json.dumps(
            value,
            ensure_ascii=True
        ).encode("utf-8")
    )


# ==========================================================
# LOAD AND VALIDATE UPSTREAM ARTIFACTS
# ==========================================================

def load_artifacts():

    print("\nChecking Step 16 index manifest...")

    index_summary = read_json(

        STEP16 / "vector_database_summary.json"
    )

    require(

        index_summary["stage_passed"] is True,

        "Step 16 has not passed"
    )

    manifest_path = (

        ROOT / index_summary["index_manifest"]
    )

    require(

        sha256(manifest_path)

        == index_summary["index_manifest_sha256"],

        "Index manifest hash mismatch"
    )

    manifest = read_json(
        manifest_path
    )

    matches = [

        row

        for row in manifest["indexes"]

        if row["index_id"] == INDEX_ID
    ]

    require(

        len(matches) == 1,

        "Expected index not found"
    )

    info = matches[0]

    require(

        info["vector_rows"] == EXPECTED_ROWS

        and info["dimension"] == DIMENSION

        and info["strategy"] == STRATEGY

        and info["model_id"] == s14.MODEL_ID

        and info["model_revision"] == s14.REVISION

        and info["max_input_tokens"] == 256

        and info["metric"]
        == "normalized_inner_product",

        "Index configuration mismatch"
    )

    index_path = ROOT / info["index_path"]

    meta_path = ROOT / info["metadata_path"]

    vector_path = ROOT / info["source_vector_path"]

    snapshot = ROOT / info["model_snapshot_path"]

    weights = snapshot / "model.safetensors"

    tracked = {

        manifest_path:
            index_summary["index_manifest_sha256"],

        index_path:
            info["index_sha256"],

        meta_path:
            info["metadata_sha256"],

        vector_path:
            info["source_vector_sha256"],

        weights:
            info["model_weights_sha256"]
    }

    for path, digest in tracked.items():

        require(

            sha256(path) == digest,

            f"Artifact hash mismatch: {path.name}"
        )

    print("Index and model hashes verified.")

    index = faiss.read_index(
        str(index_path)
    )

    metadata = read_jsonl(meta_path)

    vectors = np.load(

        vector_path,

        allow_pickle=False
    )

    require(

        index.ntotal == len(metadata)

        == EXPECTED_ROWS

        and index.d == DIMENSION

        and index.metric_type
        == faiss.METRIC_INNER_PRODUCT,

        "Index row or dimension mismatch"
    )

    s14.check_vectors(

        vectors,

        EXPECTED_ROWS,

        DIMENSION
    )

    for start in range(
        0,
        EXPECTED_ROWS,
        1024
    ):

        block = vectors[start:start + 1024]

        restored = index.reconstruct_n(

            start,

            len(block)
        )

        require(

            np.array_equal(restored, block),

            "Index vector reconstruction mismatch"
        )

    original_rows, chunk_summary = (
        s14.load_chunks()
    )

    vector_stage.s15.verify_metadata(

        original_rows[STRATEGY],

        metadata,

        256
    )

    require(

        chunk_summary["documents"] == 15,

        "Unexpected corpus document count"
    )

    for row in metadata:

        require(

            row["evidence_type"]
            == "native_text_candidate"

            and row["ocr_evidence_enabled"] is False

            and row["table_cell_evidence_enabled"]
            is False,

            "Unverified evidence entered the index"
        )

    print("Source metadata and vector alignment verified.")

    final_llm_path = (
        STEP19 / "final_llm_summary.json"
    )

    final_llm = read_json(final_llm_path)

    require(

        final_llm["stage_passed"] is True

        and final_llm["selected_model"] == MODEL

        and final_llm["heldout_questions_used"] == 0

        and final_llm["literal_evidence_guard_enabled"]

        and final_llm["model_assisted_verification_enabled"],

        "Step 19 qualification gate failed"
    )

    tracked[final_llm_path] = sha256(
        final_llm_path
    )

    print("Step 19 qualification verified.")

    return {

        "index": index,

        "metadata": metadata,

        "vectors": vectors,

        "manifest": info,

        "snapshot": snapshot,

        "tracked": tracked,

        "llm_digest": final_llm["model_digest"]
    }


# ==========================================================
# LOAD LOCAL EMBEDDING MODEL
# ==========================================================

def load_encoder(artifacts):

    import torch

    from sentence_transformers import (
        SentenceTransformer
    )

    torch.set_num_threads(4)

    torch.manual_seed(42)

    model = SentenceTransformer(

        str(artifacts["snapshot"]),

        device="cpu",

        trust_remote_code=False,

        local_files_only=True,

        model_kwargs={
            "use_safetensors": True
        }
    )

    model.eval()

    require(

        model.get_sentence_embedding_dimension()
        == DIMENSION

        and int(model.max_seq_length) == 256,

        "Embedding model configuration mismatch"
    )

    return model


def encode_question(model, question):

    question = " ".join(
        question.split()
    )

    require(
        bool(question),
        "Empty question"
    )

    def length_fn(text):

        return len(

            model.tokenizer(

                text,

                add_special_tokens=True,

                truncation=False,

                verbose=False

            )["input_ids"]
        )

    def encoder(items):

        return model.encode(

            items,

            device="cpu",

            batch_size=16,

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=False
        )

    started = time.perf_counter()

    vector, pieces, limits = s14.embed_texts(

        [question],

        encoder,

        length_fn,

        256,

        DIMENSION
    )

    return (

        vector,

        {

            "embedding_pieces": pieces[0],

            "max_piece_tokens": limits[0],

            "embedding_seconds": round(

                time.perf_counter() - started,

                6
            )
        }
    )


# ==========================================================
# DENSE DOCUMENT RETRIEVAL
# ==========================================================

def retrieve(artifacts, model, question):

    vector, timing = encode_question(

        model,

        question
    )

    started = time.perf_counter()

    scores, indices = artifacts["index"].search(

        vector,

        TOP_K
    )

    timing["index_search_seconds"] = round(

        time.perf_counter() - started,

        6
    )

    vector_stage.verify_search(

        artifacts["vectors"],

        vector[0],

        scores[0],

        indices[0],

        TOP_K
    )

    passages = []

    for rank, (score, index_id) in enumerate(

        zip(scores[0], indices[0]),

        start=1
    ):

        index_id = int(index_id)

        row = artifacts["metadata"][index_id]

        require(

            row["embedding_row"] == index_id,

            "Retrieved row alignment mismatch"
        )

        passages.append({

            **row,

            "rank": rank,

            "cosine_score": float(score),

            "retrieval_method":
                "dense_minilm_faiss"
        })

    return passages, timing


# ==========================================================
# CONTEXT PACKING
# ==========================================================

def make_context(passages):

    return [

        {

            "source_id": f"S{index}",

            "document_id":
                passage["document_id"],

            "title":
                passage["title"],

            "pdf_page":
                passage["page_number"],

            "text":
                passage["text"]
        }

        for index, passage in enumerate(

            passages,

            start=1
        )
    ]


def generation_size(question, context):

    return byte_size(

        llm.build_payload(

            question,

            context
        )
    )


def pack_context(question, retrieved):

    selected = []

    for passage in retrieved[

        :MAX_CONTEXT_PASSAGES

    ]:

        candidate = selected + [passage]

        context = make_context(candidate)

        size = generation_size(

            question,

            context
        )

        if size > GENERATION_BYTE_BUDGET:

            # Stop at a complete passage boundary.
            # Never silently shorten source text.

            break

        selected.append(passage)

    return (

        selected,

        make_context(selected)
    )


def verification_size(

    question,

    context,

    answer
):

    messages = [

        {

            "role": "system",

            "content":
                verifier.VERIFIER_PROMPT
        },

        {

            "role": "user",

            "content": json.dumps({

                "question": question,

                "evidence": context,

                "proposed_answer": answer

            }, ensure_ascii=False)
        }
    ]

    return byte_size(messages)


# ==========================================================
# GOLD-SPAN DIAGNOSTICS
# ==========================================================

def span_hit(passage, evidence):

    if passage["document_id"] != evidence["document_id"]:

        return False

    if passage["run_id"] != evidence["run_id"]:

        return False

    if passage["source_sha256"] != evidence["source_sha256"]:

        return False

    if passage["page_number"] != evidence["page_number"]:

        return False

    start = evidence["run_word_start"]

    end = evidence[
        "run_word_end_exclusive"
    ]

    if not (

        passage["run_word_start"] <= start

        and passage["run_word_end_exclusive"] >= end
    ):

        return False

    offset = start - passage["run_word_start"]

    length = end - start

    words = passage["text"].split()

    return (

        words[offset:offset + length]

        == evidence["quote"].split()
    )


def gold_diagnostics(evidence, retrieved, packed):

    details = []

    for item in evidence:

        ranks = [

            passage["rank"]

            for passage in retrieved

            if span_hit(passage, item)
        ]

        included = any(

            span_hit(passage, item)

            for passage in packed
        )

        details.append({

            "document_id": item["document_id"],

            "page_number": item["page_number"],

            "first_hit_rank":

                min(ranks) if ranks else None,

            "packed_span_hit": included
        })

    return {

        "required_spans": len(evidence),

        "retrieved_spans": sum(

            row["first_hit_rank"] is not None

            for row in details
        ),

        "packed_spans": sum(

            row["packed_span_hit"]

            for row in details
        ),

        "all_spans_retrieved":

            all(

                row["first_hit_rank"] is not None

                for row in details

            ) if details else None,

        "all_spans_packed":

            all(

                row["packed_span_hit"]

                for row in details

            ) if details else None,

        "details": details
    }


# ==========================================================
# GENERATION AND RESPONSE VALIDATION
# ==========================================================

def generate_answer(session, question, context):

    answer = guard.abstain()

    raw = ""

    generated = None

    verification = None

    error = None

    precheck = guard.coverage_report(

        question,

        context
    )

    audit = {

        "action": "pre_generation_abstention",

        **precheck
    }

    if precheck["passed"]:

        try:

            generated = llm.generate(

                session,

                question,

                context
            )

            raw = generated["raw_response"]

            require(

                generated["completed"],

                "LLM generation did not complete"
            )

            require(

                generated.get("done_reason")
                != "length",

                "LLM output truncated"
            )

            llm.validate_response(

                raw,

                context
            )

            parsed = json.loads(raw)

            answer, audit = guard.screen_answer(

                question,

                context,

                parsed
            )

            if answer["status"] == "answered":

                size = verification_size(

                    question,

                    context,

                    answer
                )

                if size > VERIFICATION_BYTE_BUDGET:

                    answer = guard.abstain()

                    audit = {

                        "action":
                            "verification_budget_abstention",

                        "message_bytes": size
                    }

                else:

                    verification = (

                        verifier.verify_answer(

                            session,

                            question,

                            context,

                            answer
                        )
                    )

                    require(

                        verification["error"] is None,

                        "Verifier execution failed"
                    )

                    answer = verifier.apply_verdict(

                        answer,

                        verification
                    )

        except Exception as exc:

            error = str(exc)

            answer = guard.abstain()

            audit = {

                "action": "execution_error",

                "reason": error
            }

    llm.validate_response(

        json.dumps(answer),

        context
    )

    return {

        "answer": answer,

        "raw_generation": raw,

        "generation_called":
            generated is not None,

        "generation_seconds":

            generated["latency_seconds"]

            if generated else 0.0,

        "verification": verification,

        "coverage_audit": audit,

        "execution_error": error
    }


# ==========================================================
# SINGLE RAG QUERY
# ==========================================================

def run_rag(

    artifacts,

    model,

    session,

    question,

    question_id
):

    started = time.perf_counter()

    question = " ".join(
        question.split()
    )

    require(
        bool(question),
        "Question cannot be empty"
    )

    require(

        len(question.encode("utf-8")) <= 500,

        "Question exceeds this pilot's input budget"
    )

    retrieved, timing = retrieve(

        artifacts,

        model,

        question
    )

    packed, context = pack_context(

        question,

        retrieved
    )

    result = generate_answer(

        session,

        question,

        context
    )

    citations = []

    for source_id in result["answer"]["citations"]:

        match = [

            (source, passage)

            for source, passage

            in zip(context, packed)

            if source["source_id"] == source_id
        ]

        require(

            len(match) == 1,

            "Citation could not be resolved"
        )

        source, passage = match[0]

        citations.append({

            "source_id": source_id,

            "document_id":
                passage["document_id"],

            "title":
                passage["title"],

            "pdf_page":
                passage["page_number"],

            "chunk_id":
                passage["chunk_id"],

            "source_url":
                passage["source_url"],

            "source_sha256":
                passage["source_sha256"],

            "start_line":
                passage["start_line"],

            "end_line":
                passage["end_line"],

            "cosine_score":
                passage["cosine_score"],

            "text":
                passage["text"]
        })

    return {

        "question_id": question_id,

        "question": question,

        "retrieved_passages": retrieved,

        "packed_passages": packed,

        "context": context,

        "context_payload_bytes":
            generation_size(question, context),

        "resolved_citations": citations,

        **result,

        **timing,

        "total_seconds": round(

            time.perf_counter() - started,

            4
        )
    }


# ==========================================================
# CONTROLLED SOFTWARE TESTS
# ==========================================================

def tests():

    passage = {

        "document_id": "TEST",

        "title": "Controlled document",

        "page_number": 1,

        "source_sha256": "test-hash",

        "run_id": "RUN1",

        "run_word_start": 0,

        "run_word_end_exclusive": 4,

        "text": "alpha beta gamma delta",

        "rank": 1
    }

    evidence = {

        "document_id": "TEST",

        "page_number": 1,

        "source_sha256": "test-hash",

        "run_id": "RUN1",

        "run_word_start": 1,

        "run_word_end_exclusive": 3,

        "quote": "beta gamma"
    }

    packed, context = pack_context(

        "What is beta?",

        [passage]
    )

    checks = {

        "matching_gold_span":

            span_hit(passage, evidence),

        "wrong_document_rejected":

            not span_hit(

                passage,

                {**evidence, "document_id": "OTHER"}
            ),

        "wrong_quote_rejected":

            not span_hit(

                passage,

                {**evidence, "quote": "alpha beta"}
            ),

        "partial_span_rejected":

            not span_hit(

                passage,

                {

                    **evidence,

                    "run_word_end_exclusive": 6
                }
            ),

        "complete_passage_preserved":

            context[0]["text"] == passage["text"],

        "citation_id_assigned":

            context[0]["source_id"] == "S1",

        "context_budget_respected":

            generation_size(

                "What is beta?",

                context

            ) <= GENERATION_BYTE_BUDGET,

        "empty_context_supported":

            pack_context(

                "What is beta?",

                []

            ) == ([], []),

        "gold_answer_not_in_context":

            "reference_answer" not in context[0],

        "unanswerable_span_not_scored":

            gold_diagnostics(

                [],

                packed,

                packed

            )["all_spans_retrieved"] is None
    }

    print("\nCONTROLLED SOFTWARE TESTS")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status} - {name}")

    require(

        all(checks.values()),

        "Controlled software tests failed"
    )

    return checks


# ==========================================================
# HTML DASHBOARD
# ==========================================================

def create_dashboard(path, results, summary):

    def esc(value):

        return html.escape(str(value))

    cards = ""

    for row in results:

        sources = ""

        packed_ids = {

            p["chunk_id"]

            for p in row["packed_passages"]
        }

        for passage in row["retrieved_passages"]:

            included = (

                "Included in LLM context"

                if passage["chunk_id"] in packed_ids

                else "Retrieved only"
            )

            url = passage["source_url"]

            link = (

                f'<a href="{esc(url)}">Open source PDF</a>'

                if url.startswith(
                    ("https://", "http://")
                )

                else ""
            )

            sources += f"""

            <details class="source">

                <summary>

                    Rank {passage["rank"]}

                    | {esc(passage["document_id"])}

                    | PDF page {passage["page_number"]}

                    | Similarity
                    {passage["cosine_score"]:.4f}

                </summary>

                <h3>{esc(passage["title"])}</h3>

                <p>{esc(included)}</p>

                <p>
                    Chunk: {esc(passage["chunk_id"])}
                </p>

                <pre>{esc(passage["text"])}</pre>

                {link}

            </details>

            """

        citations = "".join(

            f"<li>{esc(c['source_id'])} — "
            f"{esc(c['title'])}, "
            f"PDF page {c['pdf_page']}</li>"

            for c in row["resolved_citations"]
        )

        diagnostic = esc(

            json.dumps(

                row.get("gold_diagnostics", {}),

                indent=2
            )
        )

        reference = esc(

            row.get(

                "reference_answer",

                "Not supplied for interactive query"
            )
        )

        cards += f"""

        <section class="card">

            <h2>{esc(row["question_id"])}</h2>

            <h3>Question</h3>

            <p>{esc(row["question"])}</p>

            <h3>Generated RAG answer</h3>

            <p>{esc(row["answer"]["answer"])}</p>

            <p>Status: {esc(row["answer"]["status"])}</p>

            <h3>Resolved citations</h3>

            <ul>{citations or "<li>None</li>"}</ul>

            <h3>Retrieved PDF passages</h3>

            {sources}

            <details>

                <summary>Reference answer and diagnostics</summary>

                <p>{reference}</p>

                <pre>{diagnostic}</pre>

            </details>

            <p>Total latency: {row["total_seconds"]} s</p>

        </section>

        """

    report = esc(
        json.dumps(summary, indent=2)
    )

    page = f"""

    <!DOCTYPE html>

    <html>

    <head>

        <meta charset="utf-8">

        <title>DocuMind AI | Basic RAG</title>

        <style>

            body {{

                background: #0b1220;

                color: #e2e8f0;

                padding: 30px;

                font-family: Arial, sans-serif;

                line-height: 1.6;
            }}

            h1, h2, h3 {{
                color: #38bdf8;
            }}

            .card {{

                background: #1e293b;

                border: 1px solid #334155;

                border-radius: 14px;

                padding: 25px;

                margin-bottom: 22px;
            }}

            .grid {{

                display: grid;

                grid-template-columns:
                    repeat(auto-fit, minmax(220px, 1fr));

                gap: 18px;
            }}

            .source {{

                background: #111827;

                padding: 15px;

                margin: 12px 0;

                border-radius: 8px;
            }}

            pre {{

                white-space: pre-wrap;

                overflow-wrap: anywhere;
            }}

            a {{
                color: #38bdf8;
            }}

            summary {{
                cursor: pointer;
            }}

        </style>

    </head>

    <body>

        <h1>DOCUMIND AI | Basic RAG Dashboard</h1>

        <p>

            Native PDF text retrieval, local answer generation
            and provisional evidence verification.

            Answers require semantic review.

        </p>

        <div class="grid">

            <div class="card">

                <h3>Indexed chunks</h3>

                <h1>{summary["indexed_chunks"]}</h1>

            </div>

            <div class="card">

                <h3>Processed questions</h3>

                <h1>{summary["processed_questions"]}</h1>

            </div>

            <div class="card">

                <h3>Answered</h3>

                <h1>{summary["answered"]}</h1>

            </div>

            <div class="card">

                <h3>Abstained</h3>

                <h1>{summary["abstained"]}</h1>

            </div>

        </div>

        <h2>{esc(summary["status"])}</h2>

        {cards}

        <h2>Execution Summary</h2>

        <pre>{report}</pre>

    </body>

    </html>

    """

    path.write_text(

        page,

        encoding="utf-8"
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main(interactive_question=None):

    started = time.perf_counter()

    print("=" * 60)

    print("DOCUMIND AI")

    print("STEP 20 - BASIC RAG IMPLEMENTATION")

    print("=" * 60)

    llm.MODEL = MODEL

    faiss.omp_set_num_threads(1)

    checks = tests()

    artifacts = load_artifacts()

    print("\nLoading local MiniLM model...")

    model = load_encoder(artifacts)

    print("\nVerifying frozen evaluation dataset...")

    development, frozen_summary = (
        llm.load_development()
    )

    fixed_chunks_path = (

        s14.step13.FILES[STRATEGY]
    )

    require(

        sha256(fixed_chunks_path)

        == frozen_summary["corpus_hashes"][STRATEGY],

        "Frozen corpus differs from indexed corpus"
    )

    require(

        len(development) == 8,

        "Unexpected development case count"
    )

    session = llm.create_session()

    initial_model = llm.get_model_info(
        session
    )

    require(

        initial_model["digest"]

        == artifacts["llm_digest"],

        "Local LLM digest mismatch"
    )

    results = []

    if interactive_question is not None:

        questions = [{

            "question_id": "USER_QUERY",

            "question": interactive_question
        }]

    else:

        questions = development

    print("\nExecuting RAG queries...")

    for index, item in enumerate(

        questions,

        start=1
    ):

        print(

            f"\n[{index}/{len(questions)}] "

            f"{item['question_id']}"
        )

        print("Question:", item["question"])

        # Gold evidence and reference answers
        # are not arguments to run_rag.

        result = run_rag(

            artifacts,

            model,

            session,

            item["question"],

            item["question_id"]
        )

        if interactive_question is None:

            result["category"] = item["category"]

            result["reference_answer"] = (

                item["reference_answer"]
            )

            result["answerable"] = item["answerable"]

            result["gold_diagnostics"] = (

                gold_diagnostics(

                    item["evidence"],

                    result["retrieved_passages"],

                    result["packed_passages"]
                )
            )

            expected_status = (

                "answered"

                if item["answerable"]

                else "abstain"
            )

            result["status_match"] = (

                result["answer"]["status"]
                == expected_status
            )

        results.append(result)

        print(

            "Retrieved passages:",

            len(result["retrieved_passages"])
        )

        print(

            "Packed passages:",

            len(result["packed_passages"])
        )

        print(

            "Status:",

            result["answer"]["status"]
        )

        print(

            "Answer:",

            result["answer"]["answer"]
        )

        for citation in result["resolved_citations"]:

            print(

                "Source:",

                citation["document_id"],

                "| PDF page:",

                citation["pdf_page"]
            )

        if result["execution_error"]:

            print(

                "Execution error:",

                result["execution_error"]
            )

    final_model = llm.get_model_info(
        session
    )

    session.close()

    llm.load_development()

    artifacts_preserved = all(

        sha256(path) == digest

        for path, digest

        in artifacts["tracked"].items()
    )

    model_unchanged = (

        final_model["digest"]

        == artifacts["llm_digest"]
    )

    errors = sum(

        row["execution_error"] is not None

        for row in results
    )

    answered = sum(

        row["answer"]["status"] == "answered"

        for row in results
    )

    generations = sum(

        row["generation_called"]

        for row in results
    )

    answerable_rows = [

        row

        for row in results

        if row.get("answerable")
        is True
    ]

    retrieval_hits = sum(

        row["gold_diagnostics"][
            "all_spans_retrieved"
        ] is True

        for row in answerable_rows
    )

    packed_hits = sum(

        row["gold_diagnostics"][
            "all_spans_packed"
        ] is True

        for row in answerable_rows
    )

    pipeline_passed = all([

        len(results) == len(questions),

        all(

            len(row["retrieved_passages"]) == TOP_K

            for row in results
        ),

        errors == 0,

        artifacts_preserved,

        model_unchanged
    ])

    # This is an implementation gate,
    # not a retrieval accuracy threshold.

    stage_passed = (

        pipeline_passed

        and interactive_question is None

        and generations > 0

        and answered > 0
    )

    summary = {

        "project": "DocuMind AI",

        "step": 20,

        "mode":

            "interactive"

            if interactive_question is not None

            else "development",

        "documents": 15,

        "indexed_chunks": EXPECTED_ROWS,

        "index_id": INDEX_ID,

        "chunking_strategy": STRATEGY,

        "embedding_model": s14.MODEL_ID,

        "embedding_dimension": DIMENSION,

        "llm_model": MODEL,

        "top_k": TOP_K,

        "max_context_passages":
            MAX_CONTEXT_PASSAGES,

        "processed_questions":
            len(results),

        "generation_calls": generations,

        "answered": answered,

        "abstained":
            len(results) - answered,

        "execution_errors": errors,

        "answerable_development_questions":
            len(answerable_rows),

        "all_gold_spans_retrieved_at_5":
            retrieval_hits,

        "all_gold_spans_in_packed_context":
            packed_hits,

        "all_span_hit_at_5_pct":

            round(

                100 * retrieval_hits
                / len(answerable_rows),

                2

            ) if answerable_rows else None,

        "development_status_matches":

            sum(

                row.get("status_match") is True

                for row in results

            ) if interactive_question is None

            else None,

        "context_truncated_passages": 0,

        "conservative_context_budget": True,

        "index_artifacts_preserved":
            artifacts_preserved,

        "model_digest_unchanged":
            model_unchanged,

        "gold_evidence_sent_to_generator":
            False,

        "reference_answers_sent_to_generator":
            False,

        "heldout_questions_used": 0,

        "ocr_retrieval_enabled": False,

        "table_cell_retrieval_enabled": False,

        "source_citation_ids_resolved":
            True,

        "independent_semantic_accuracy_evaluated":
            False,

        "final_strategy_selected":
            False,

        "controlled_tests": checks,

        "pipeline_passed": pipeline_passed,

        "stage_passed": stage_passed,

        "status":

            "BASIC_RAG_IMPLEMENTATION_PASSED"

            if stage_passed

            else (

                "INTERACTIVE_QUERY_COMPLETE"

                if interactive_question is not None

                and pipeline_passed

                else "REVIEW_REQUIRED"
            ),

        "scope":

            "Development-only dense retrieval baseline. "
            "Exact reviewed source-span containment is "
            "measured separately from answer status. "
            "Neither is independent semantic accuracy.",

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    output = OUTPUT / datetime.now().strftime(

        "run_%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(

        parents=True,

        exist_ok=False
    )

    save_json(

        output / "basic_rag_summary.json",

        summary
    )

    with (

        output / "rag_results.jsonl"

    ).open(

        "w",

        encoding="utf-8"

    ) as file:

        for row in results:

            file.write(

                json.dumps(

                    row,

                    ensure_ascii=False

                ) + "\n"
            )

    with (

        output / "rag_query_metrics.csv"

    ).open(

        "w",

        newline="",

        encoding="utf-8-sig"

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "question_id",

            "question",

            "retrieved_passages",

            "packed_passages",

            "all_gold_spans_retrieved",

            "all_gold_spans_packed",

            "answer_status",

            "status_match",

            "embedding_seconds",

            "index_search_seconds",

            "generation_seconds",

            "total_seconds",

            "execution_error"
        ])

        for row in results:

            gold = row.get(
                "gold_diagnostics",
                {}
            )

            writer.writerow([

                row["question_id"],

                row["question"],

                len(row["retrieved_passages"]),

                len(row["packed_passages"]),

                gold.get("all_spans_retrieved"),

                gold.get("all_spans_packed"),

                row["answer"]["status"],

                row.get("status_match"),

                row["embedding_seconds"],

                row["index_search_seconds"],

                row["generation_seconds"],

                row["total_seconds"],

                row["execution_error"]
            ])

    with (

        output / "retrieval_results.csv"

    ).open(

        "w",

        newline="",

        encoding="utf-8-sig"

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "question_id",

            "rank",

            "document_id",

            "title",

            "pdf_page",

            "chunk_id",

            "cosine_score",

            "included_in_context",

            "source_url",

            "text"
        ])

        for row in results:

            packed_ids = {

                p["chunk_id"]

                for p in row["packed_passages"]
            }

            for passage in row["retrieved_passages"]:

                writer.writerow([

                    row["question_id"],

                    passage["rank"],

                    passage["document_id"],

                    passage["title"],

                    passage["page_number"],

                    passage["chunk_id"],

                    passage["cosine_score"],

                    passage["chunk_id"] in packed_ids,

                    passage["source_url"],

                    passage["text"]
                ])

    create_dashboard(

        output / "basic_rag_dashboard.html",

        results,

        summary
    )

    print("\n" + "=" * 60)

    print("STEP 20 BASIC RAG SUMMARY")

    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nOutputs saved:", output)

    print(summary["status"])


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--self-test",

        action="store_true"
    )

    parser.add_argument(

        "--query",

        type=str,

        default=None
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            tests()

            print(

                "\nALL CONTROLLED SOFTWARE TESTS PASSED"
            )

        else:

            main(args.query)

    except Exception as exc:

        print(

            "\nSTEP 20 STOPPED:",

            exc,

            file=sys.stderr
        )

        sys.exit(1)