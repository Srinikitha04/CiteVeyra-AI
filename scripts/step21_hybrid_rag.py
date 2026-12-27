import argparse
import csv
import hashlib
import html
import json
import math
import sys
import time

from datetime import datetime
from pathlib import Path

import numpy as np

import step20_basic_rag as basic
import step17_bm25_keyword_search as bm25
import step19_llm_integration as llm
import step19d_answer_completeness as verifier
import step19e_final_llm_validation as guard


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "hybrid_rag"

BM25_RUN = (
    ROOT / "outputs" / "bm25_keyword_search"
    / "run_20261225_152800_087743"
)

BASELINE_RUN = (
    ROOT / "outputs" / "basic_rag"
    / "run_20261225_173048_073730"
)

STRATEGY = "fixed_words"

MODEL = "qwen2.5:1.5b"

EXPECTED_ROWS = 10442

DIMENSION = 384

CANDIDATE_K = 20

RRF_K = 60

MAX_PASSAGES = 5

MIN_PASSAGE_WORDS = 20

CONTEXT_SIZE = 8192

PROMPT_BYTE_BUDGET = 6500

ANSWER_RESERVE_BYTES = 1600

GENERATION_LIMIT = 384

VERIFICATION_LIMIT = 192


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def read_jsonl(path):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as handle:

        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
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


def save_jsonl(path, records):

    with Path(path).open(
        "w",
        encoding="utf-8"
    ) as handle:

        for record in records:

            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )


def save_csv(path, records):

    if not records:
        return

    columns = list(
        dict.fromkeys(
            key
            for record in records
            for key in record
        )
    )

    with Path(path).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(records)


def abstain():

    return {
        "status": "abstain",
        "answer": "Insufficient evidence.",
        "citations": []
    }


def normalize_text(text):

    return " ".join(
        text.casefold().split()
    )


def text_key(text):

    return hashlib.sha256(
        normalize_text(text).encode("utf-8")
    ).hexdigest()


def percentage(a, b):

    return round(
        100.0 * a / b,
        4
    ) if b else None


# ==========================================================
# RECIPROCAL RANK FUSION
# ==========================================================

def reciprocal_rank_fusion(
    dense_rows,
    lexical_rows,
    constant=RRF_K
):

    require(
        constant > 0,
        "Invalid RRF constant"
    )

    require(
        len(dense_rows) == len(set(dense_rows)),
        "Duplicate dense rows"
    )

    require(
        len(lexical_rows) == len(set(lexical_rows)),
        "Duplicate BM25 rows"
    )

    scores = {}

    for ranking in (
        dense_rows,
        lexical_rows
    ):

        for rank, row in enumerate(
            ranking,
            start=1
        ):

            scores[row] = (
                scores.get(row, 0.0)
                + 1.0 / (constant + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            item[0]
        )
    )


# ==========================================================
# ARTIFACT VALIDATION
# ==========================================================

def load_bm25_artifacts(dense_metadata):

    summary_path = (
        BM25_RUN / "bm25_summary.json"
    )

    summary = read_json(summary_path)

    require(
        summary["stage_passed"] is True,
        "Step 17 gate failed"
    )

    manifest_path = (
        ROOT / summary["index_manifest"]
    )

    require(
        sha256(manifest_path)
        == summary["index_manifest_sha256"],
        "BM25 manifest hash mismatch"
    )

    manifest = read_json(manifest_path)

    require(
        manifest["k1"] == bm25.K1
        and manifest["b"] == bm25.B,
        "BM25 parameter mismatch"
    )

    entry = next(
        row
        for row in manifest["indexes"]
        if row["strategy"] == STRATEGY
    )

    tracked = {
        summary_path: sha256(summary_path),
        manifest_path: sha256(manifest_path)
    }

    for name in (
        "metadata",
        "vocabulary",
        "postings"
    ):

        path = ROOT / entry[name + "_path"]

        expected = entry[name + "_sha256"]

        require(
            sha256(path) == expected,
            f"BM25 {name} hash mismatch"
        )

        tracked[path] = expected

    lexical_metadata = read_jsonl(
        ROOT / entry["metadata_path"]
    )

    require(
        len(lexical_metadata)
        == len(dense_metadata)
        == EXPECTED_ROWS,
        "Dense/BM25 row count mismatch"
    )

    for index, (
        lexical,
        dense
    ) in enumerate(
        zip(
            lexical_metadata,
            dense_metadata
        )
    ):

        require(
            all(
                dense.get(key) == value
                for key, value
                in lexical.items()
            ),
            f"Source metadata mismatch at row {index}"
        )

        require(
            dense["embedding_row"] == index,
            f"Embedding row mismatch at {index}"
        )

    index = bm25.load_index(
        ROOT / entry["vocabulary_path"],
        ROOT / entry["postings_path"]
    )

    require(
        index["n"]
        == entry["chunk_rows"]
        == EXPECTED_ROWS,
        "BM25 index size mismatch"
    )

    # Rebuild lexical postings from the same
    # native-text rows and compare with disk.

    rebuilt = bm25.build([
        row["text"]
        for row in lexical_metadata
    ])

    require(
        rebuilt["vocab"] == index["vocab"],
        "BM25 vocabulary mismatch"
    )

    require(
        all(
            np.array_equal(
                rebuilt["arrays"][key],
                index["arrays"][key]
            )
            for key in index["arrays"]
        ),
        "BM25 posting reconstruction mismatch"
    )

    return index, tracked


def load_baseline():

    summary_path = (
        BASELINE_RUN / "basic_rag_summary.json"
    )

    summary = read_json(summary_path)

    require(
        summary["stage_passed"] is True,
        "Step 20 implementation gate failed"
    )

    require(
        summary["mode"] == "development",
        "Step 20 baseline is not development mode"
    )

    require(
        summary["processed_questions"] == 8,
        "Unexpected baseline question count"
    )

    require(
        summary["index_id"] == "minilm_fixed_words",
        "Unexpected baseline index"
    )

    require(
        summary["llm_model"] == MODEL,
        "Baseline LLM mismatch"
    )

    require(
        summary["heldout_questions_used"] == 0,
        "Unexpected baseline test-set usage"
    )

    return summary


# ==========================================================
# RETRIEVAL
# ==========================================================

def retrieve_candidates(
    artifacts,
    lexical_index,
    encoder,
    question
):

    start = time.perf_counter()

    vector, encoding_timing = (
        basic.encode_question(
            encoder,
            question
        )
    )

    vector = np.asarray(
        vector,
        dtype=np.float32
    ).reshape(1, -1)

    require(
        vector.shape == (1, DIMENSION),
        "Invalid query embedding dimension"
    )

    require(
        np.isfinite(vector).all(),
        "Nonfinite query vector"
    )

    require(
        abs(
            float(np.linalg.norm(vector)) - 1.0
        ) < 1e-4,
        "Query embedding not normalized"
    )

    dense_start = time.perf_counter()

    scores, ids = artifacts["index"].search(
        vector,
        CANDIDATE_K
    )

    basic.vector_stage.verify_search(
        artifacts["vectors"],
        vector[0],
        scores[0],
        ids[0],
        CANDIDATE_K
    )

    dense_ms = (
        time.perf_counter() - dense_start
    ) * 1000

    dense_rows = [
        int(row)
        for row in ids[0]
    ]

    dense_scores = {
        int(row): float(score)
        for row, score in zip(
            ids[0],
            scores[0]
        )
    }

    lexical_start = time.perf_counter()

    lexical = bm25.search(
        lexical_index,
        question,
        CANDIDATE_K
    )

    lexical_ms = (
        time.perf_counter() - lexical_start
    ) * 1000

    lexical_rows = [
        row
        for row, score in lexical
    ]

    lexical_scores = dict(lexical)

    dense_ranks = {
        row: rank
        for rank, row in enumerate(
            dense_rows,
            start=1
        )
    }

    lexical_ranks = {
        row: rank
        for rank, row in enumerate(
            lexical_rows,
            start=1
        )
    }

    fused = reciprocal_rank_fusion(
        dense_rows,
        lexical_rows
    )

    fused_scores = dict(fused)

    def make_passage(row, rank, method):

        passage = dict(
            artifacts["metadata"][row]
        )

        # Compute actual cosine score even for rows
        # found only through BM25.

        cosine = dense_scores.get(row)

        if cosine is None:

            cosine = float(
                artifacts["vectors"][row]
                @ vector[0]
            )

        passage.update(
            rank=rank,
            row_index=row,
            retrieval_method=method,
            dense_rank=dense_ranks.get(row),
            bm25_rank=lexical_ranks.get(row),
            cosine_score=cosine,
            bm25_score=lexical_scores.get(row),
            rrf_score=fused_scores.get(row)
        )

        require(
            math.isfinite(cosine),
            "Nonfinite cosine score"
        )

        return passage

    dense_passages = [
        make_passage(
            row,
            rank,
            "dense"
        )
        for rank, row in enumerate(
            dense_rows,
            start=1
        )
    ]

    hybrid_passages = [
        make_passage(
            row,
            rank,
            "hybrid_rrf"
        )
        for rank, (row, score) in enumerate(
            fused[:CANDIDATE_K],
            start=1
        )
    ]

    timing = {
        "dense_search_ms": round(
            dense_ms,
            4
        ),
        "bm25_search_ms": round(
            lexical_ms,
            4
        ),
        "shared_retrieval_ms": round(
            (
                time.perf_counter()
                - start
            ) * 1000,
            4
        ),
        "dense_candidates": len(
            dense_rows
        ),
        "bm25_candidates": len(
            lexical_rows
        ),
        "candidate_union": len(fused),
        "candidate_intersection": len(
            set(dense_rows)
            & set(lexical_rows)
        )
    }

    return {
        "dense": dense_passages,
        "hybrid": hybrid_passages
    }, timing


# ==========================================================
# CONTEXT BUDGET
# ==========================================================

def prompt_bytes(payload):

    messages = payload.get(
        "messages",
        []
    )

    message_bytes = sum(
        len(
            message["content"].encode("utf-8")
        )
        for message in messages
    )

    schema_bytes = len(
        json.dumps(
            payload.get("format", ""),
            ensure_ascii=False
        ).encode("utf-8")
    )

    # Conservative allowance for chat-template
    # formatting and message delimiters.

    return (
        message_bytes
        + schema_bytes
        + 256
    )


def generation_payload(
    question,
    context
):

    payload = llm.build_payload(
        question,
        context
    )

    payload["model"] = MODEL

    payload["stream"] = False

    payload["options"] = {
        **payload.get("options", {}),
        "temperature": 0,
        "num_ctx": CONTEXT_SIZE,
        "num_predict": GENERATION_LIMIT,
        "seed": 42
    }

    return payload


def verification_payload(
    question,
    context,
    answer
):

    user_data = {
        "question": question,
        "evidence": context,
        "proposed_answer": answer
    }

    return {
        "model": MODEL,
        "stream": False,
        "format": verifier.VERIFIER_SCHEMA,
        "messages": [
            {
                "role": "system",
                "content": verifier.VERIFIER_PROMPT
            },
            {
                "role": "user",
                "content": json.dumps(
                    user_data,
                    ensure_ascii=False
                )
            }
        ],
        "options": {
            "temperature": 0,
            "num_ctx": CONTEXT_SIZE,
            "num_predict": VERIFICATION_LIMIT,
            "seed": 42
        }
    }


def fits_context(
    question,
    passages
):

    context = basic.make_context(
        passages
    )

    try:

        generation = generation_payload(
            question,
            context
        )

    except (RuntimeError, ValueError):

        return False

    placeholder = {
        "status": "answered",
        "answer": "x" * ANSWER_RESERVE_BYTES,
        "citations": [
            item["source_id"]
            for item in context
        ]
    }

    verification = verification_payload(
        question,
        context,
        placeholder
    )

    return (
        prompt_bytes(generation)
        <= PROMPT_BYTE_BUDGET

        and prompt_bytes(verification)
        <= PROMPT_BYTE_BUDGET
    )


# ==========================================================
# IMPROVED CONTEXT PACKING
# ==========================================================

def select_passages(
    candidates,
    fits,
    max_passages=MAX_PASSAGES,
    min_words=MIN_PASSAGE_WORDS
):

    selected = []

    seen = set()

    decisions = []

    for passage in candidates:

        key = text_key(
            passage["text"]
        )

        words = len(
            passage["text"].split()
        )

        if len(selected) >= max_passages:

            reason = "passage_limit"

        elif words < min_words:

            reason = "short_fragment"

        elif key in seen:

            reason = "duplicate_text"

        elif not fits(
            selected + [passage]
        ):

            reason = "context_budget"

        else:

            selected.append(passage)

            seen.add(key)

            reason = "included"

        decisions.append({
            "chunk_id": passage["chunk_id"],
            "rank": passage["rank"],
            "word_count": words,
            "decision": reason
        })

    return selected, decisions


def pack_context(
    question,
    candidates
):

    packed, decisions = select_passages(
        candidates,
        lambda selected: fits_context(
            question,
            selected
        )
    )

    context = basic.make_context(
        packed
    )

    require(
        len(context) <= MAX_PASSAGES,
        "Context passage limit exceeded"
    )

    require(
        len(packed)
        == len(context),
        "Context mapping mismatch"
    )

    for passage, source in zip(
        packed,
        context
    ):

        require(
            passage["text"] == source["text"],
            "Passage was modified during packing"
        )

    if context:

        require(
            fits_context(
                question,
                packed
            ),
            "Final context exceeds budget"
        )

    return packed, context, decisions


# ==========================================================
# LOCAL LLM GENERATION
# ==========================================================

def chat(session, payload):

    require(
        prompt_bytes(payload)
        <= PROMPT_BYTE_BUDGET,
        "Prompt exceeds configured byte budget"
    )

    started = time.perf_counter()

    response = session.post(
        "http://127.0.0.1:11434/api/chat",
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    require(
        result.get("done") is True,
        "Incomplete Ollama response"
    )

    require(
        result.get("done_reason") != "length",
        "LLM output reached generation limit"
    )

    content = result["message"]["content"]

    require(
        isinstance(content, str)
        and bool(content.strip()),
        "Empty model output"
    )

    prompt_tokens = int(
        result.get("prompt_eval_count", 0)
        or 0
    )

    if prompt_tokens:

        require(
            prompt_tokens
            + payload["options"]["num_predict"]
            <= CONTEXT_SIZE,
            "Reported token count exceeds context allowance"
        )

    return {
        "raw_response": content,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": int(
            result.get("eval_count", 0)
            or 0
        ),
        "done_reason": result.get(
            "done_reason"
        ),
        "seconds": round(
            time.perf_counter() - started,
            4
        )
    }


def generate_answer(
    session,
    question,
    context
):

    result = {
        "answer": abstain(),
        "generation_called": False,
        "verification_called": False,
        "raw_generation": None,
        "raw_verification": None,
        "guard_audit": None,
        "error": None,
        "abstention_reason": None
    }

    if not context:

        result["abstention_reason"] = (
            "empty_packed_context"
        )

        return result

    try:

        generation = generation_payload(
            question,
            context
        )

        result["generation_called"] = True

        raw = chat(
            session,
            generation
        )

        result["raw_generation"] = raw

        parsed = llm.validate_response(
            raw["raw_response"],
            context
        )

        screened, audit = guard.screen_answer(
            question,
            context,
            parsed
        )

        result["guard_audit"] = audit

        if screened["status"] == "abstain":

            result["abstention_reason"] = (
                "model_or_guard_abstention"
            )

            return result

        payload = verification_payload(
            question,
            context,
            screened
        )

        if (
            prompt_bytes(payload)
            > PROMPT_BYTE_BUDGET
        ):

            result["abstention_reason"] = (
                "verification_budget_exceeded"
            )

            return result

        result["verification_called"] = True

        checked = chat(
            session,
            payload
        )

        result["raw_verification"] = checked

        verdict = verifier.validate_verdict(
            checked["raw_response"]
        )

        if verdict["verdict"] != "complete":

            result["abstention_reason"] = (
                "provisional_verifier_rejected"
            )

            result["verifier_verdict"] = verdict

            return result

        result["answer"] = screened

        result["verifier_verdict"] = verdict

    except Exception as exc:

        result["error"] = str(exc)

        result["answer"] = abstain()

        result["abstention_reason"] = (
            "execution_or_contract_error"
        )

    return result


def resolve_citations(
    answer,
    packed,
    context
):

    lookup = {
        source["source_id"]: passage
        for source, passage
        in zip(
            context,
            packed
        )
    }

    resolved = []

    for citation in answer["citations"]:

        require(
            citation in lookup,
            "Unresolved citation ID"
        )

        source = lookup[citation]

        resolved.append({
            "source_id": citation,
            "document_id": source["document_id"],
            "title": source["title"],
            "pdf_page": source["page_number"],
            "chunk_id": source["chunk_id"],
            "source_url": source["source_url"]
        })

    return resolved


# ==========================================================
# MATCHED DEVELOPMENT EXPERIMENT
# ==========================================================

def evaluate_question(
    session,
    question_record,
    method,
    candidates,
    timing
):

    started = time.perf_counter()

    question = question_record["question"]

    packed, context, decisions = pack_context(
        question,
        candidates
    )

    # No reference answer or gold evidence is
    # given to the generator or verifier.

    result = generate_answer(
        session,
        question,
        context
    )

    citations = resolve_citations(
        result["answer"],
        packed,
        context
    )

    evidence = question_record.get(
        "evidence",
        []
    )

    hit5 = basic.gold_diagnostics(
        evidence,
        candidates[:5],
        packed
    )

    hit10 = basic.gold_diagnostics(
        evidence,
        candidates[:10],
        packed
    )

    hit20 = basic.gold_diagnostics(
        evidence,
        candidates[:20],
        packed
    )

    expected_status = (
        "answered"
        if question_record["answerable"]
        else "abstain"
    )

    output = {
        "question_id": question_record["question_id"],
        "question": question,
        "method": method,
        "category": question_record["category"],
        "answerable": question_record["answerable"],
        "reference_answer": (
            question_record["reference_answer"]
        ),
        "retrieved_passages": candidates,
        "packed_passages": packed,
        "packing_decisions": decisions,
        "context": context,
        "result": result,
        "resolved_citations": citations,
        "gold_at_5": hit5,
        "gold_at_10": hit10,
        "gold_at_20": hit20,
        "status_match": (
            result["answer"]["status"]
            == expected_status
            and result["error"] is None
        ),
        "timing": timing,
        "packing_generation_seconds": round(
            time.perf_counter() - started,
            4
        )
    }

    print(
        method,
        "|",
        question_record["question_id"],
        "|",
        result["answer"]["status"],
        "| contexts:",
        len(packed),
        "| gold@5:",
        hit5["all_spans_retrieved"],
        "| packed:",
        hit20["all_spans_packed"],
        flush=True
    )

    if result["error"]:

        print(
            "ERROR:",
            result["error"],
            flush=True
        )

    return output


def aggregate(records, method):

    rows = [
        row
        for row in records
        if row["method"] == method
    ]

    answerable = [
        row
        for row in rows
        if row["answerable"]
    ]

    unanswerable = [
        row
        for row in rows
        if not row["answerable"]
    ]

    n = len(answerable)

    hit5 = sum(
        row["gold_at_5"]["all_spans_retrieved"]
        is True
        for row in answerable
    )

    hit10 = sum(
        row["gold_at_10"]["all_spans_retrieved"]
        is True
        for row in answerable
    )

    hit20 = sum(
        row["gold_at_20"]["all_spans_retrieved"]
        is True
        for row in answerable
    )

    packed = sum(
        row["gold_at_20"]["all_spans_packed"]
        is True
        for row in answerable
    )

    answered = sum(
        row["result"]["answer"]["status"]
        == "answered"
        for row in rows
    )

    correct_abstentions = sum(
        row["result"]["answer"]["status"]
        == "abstain"
        and row["result"]["error"] is None
        for row in unanswerable
    )

    false_abstentions = sum(
        row["result"]["answer"]["status"]
        == "abstain"
        and row["result"]["error"] is None
        for row in answerable
    )

    return {
        "method": method,
        "questions": len(rows),
        "answerable": n,
        "answered": answered,
        "abstained": len(rows) - answered,
        "gold_hits_at_5": hit5,
        "gold_hits_at_10": hit10,
        "gold_hits_at_20": hit20,
        "gold_hit_at_5_pct": percentage(hit5, n),
        "gold_hit_at_10_pct": percentage(hit10, n),
        "gold_hit_at_20_pct": percentage(hit20, n),
        "all_gold_spans_packed": packed,
        "gold_packed_pct": percentage(packed, n),
        "status_matches": sum(
            row["status_match"]
            for row in rows
        ),
        "correct_unanswerable_abstentions": (
            correct_abstentions
        ),
        "answerable_abstentions": (
            false_abstentions
        ),
        "generation_calls": sum(
            row["result"]["generation_called"]
            for row in rows
        ),
        "verification_calls": sum(
            row["result"]["verification_called"]
            for row in rows
        ),
        "errors": sum(
            row["result"]["error"] is not None
            for row in rows
        ),
        "packed_passages": sum(
            len(row["packed_passages"])
            for row in rows
        ),
        "short_fragments_skipped": sum(
            item["decision"] == "short_fragment"
            for row in rows
            for item in row["packing_decisions"]
        ),
        "duplicate_passages_skipped": sum(
            item["decision"] == "duplicate_text"
            for row in rows
            for item in row["packing_decisions"]
        ),
        "budget_skipped": sum(
            item["decision"] == "context_budget"
            for row in rows
            for item in row["packing_decisions"]
        ),
        "median_packing_generation_seconds": round(
            float(
                np.median([
                    row["packing_generation_seconds"]
                    for row in rows
                ])
            ),
            4
        ) if rows else None
    }


# ==========================================================
# DASHBOARD
# ==========================================================

def escape(value):

    return html.escape(
        str(value)
    )


def html_table(records):

    if not records:
        return "<p>No records.</p>"

    columns = list(
        records[0]
    )

    result = [
        "<div class='scroll'><table><thead><tr>"
    ]

    for col in columns:

        result.append(
            "<th>"
            + escape(
                col.replace("_", " ")
            )
            + "</th>"
        )

    result.append(
        "</tr></thead><tbody>"
    )

    for record in records:

        result.append("<tr>")

        for col in columns:

            result.append(
                "<td>"
                + escape(
                    record.get(col, "")
                )
                + "</td>"
            )

        result.append("</tr>")

    result.append(
        "</tbody></table></div>"
    )

    return "".join(result)


def build_dashboard(
    path,
    records,
    metrics,
    summary
):

    css = """
    * {box-sizing:border-box}
    body {
        font-family:Segoe UI,Arial,sans-serif;
        margin:0;
        background:#0b1120;
        color:#e2e8f0;
    }
    main {
        max-width:1450px;
        margin:auto;
        padding:30px;
    }
    h1,h2,h3 {color:#e0f2fe}
    h1 {font-size:34px}
    h2 {margin-top:36px}
    a {color:#67e8f9}
    nav {
        padding:16px;
        border-bottom:1px solid #334155;
    }
    nav a {
        margin-right:20px;
        text-decoration:none;
    }
    .grid {
        display:grid;
        grid-template-columns:
            repeat(auto-fit,minmax(220px,1fr));
        gap:14px;
    }
    .card {
        background:#172236;
        padding:20px;
        border:1px solid #334155;
        border-radius:12px;
        margin-bottom:14px;
    }
    .value {
        color:#67e8f9;
        font-size:32px;
        font-weight:750;
    }
    .muted {color:#94a3b8}
    .good {color:#86efac}
    .warn {color:#fbbf24}
    .track {
        background:#334155;
        height:13px;
        border-radius:10px;
        overflow:hidden;
        margin:8px 0 20px;
    }
    .bar {
        background:#22d3ee;
        height:100%;
    }
    .scroll {overflow-x:auto}
    table {
        width:100%;
        border-collapse:collapse;
        background:#111b2c;
        font-size:14px;
    }
    th,td {
        text-align:left;
        padding:12px;
        border-bottom:1px solid #334155;
    }
    th {background:#24344b}
    .passage {
        background:#101827;
        border-left:4px solid #475569;
        padding:16px;
        margin:12px 0;
    }
    .included {
        border-left-color:#22c55e;
    }
    details {
        margin:10px 0;
        padding:12px;
        background:#172236;
        border-radius:8px;
    }
    summary {cursor:pointer}
    pre {
        white-space:pre-wrap;
        overflow-wrap:anywhere;
        background:#101827;
        padding:16px;
        border-radius:8px;
    }
    p {line-height:1.6}
    """

    sections = [
        "<!DOCTYPE html><html lang='en'>",
        "<head><meta charset='utf-8'>",
        "<meta name='viewport' "
        "content='width=device-width,initial-scale=1'>",
        "<title>DocuMind AI - Hybrid RAG</title>",
        "<style>",
        css,
        "</style></head><body><main>",
        "<h1>DOCUMIND AI | Hybrid RAG</h1>",
        "<p class='muted'>Development experiment: "
        "dense and hybrid retrieval with matched "
        "context and generation settings.</p>",
        "<nav>",
        "<a href='#metrics'>Comparison</a>",
        "<a href='#questions'>Questions</a>",
        "<a href='#summary'>Summary</a>",
        "</nav>"
    ]

    sections.append(
        "<div class='grid'>"
    )

    for label, value in [
        ("Indexed chunks", EXPECTED_ROWS),
        ("Development questions", 8),
        ("Matched systems", 2),
        (
            "Held-out questions used",
            summary["heldout_questions_used"]
        )
    ]:

        sections.append(
            "<div class='card'>"
            + escape(label)
            + "<div class='value'>"
            + escape(value)
            + "</div></div>"
        )

    sections.append("</div>")

    sections.append(
        "<h2 id='metrics'>Retrieval Comparison</h2>"
    )

    for metric in metrics:

        sections.append(
            "<div class='card'><h3>"
            + escape(metric["method"])
            + "</h3>"
        )

        for label, field in [
            ("Exact source Hit@5", "gold_hit_at_5_pct"),
            ("Complete evidence packed", "gold_packed_pct")
        ]:

            value = metric.get(field)

            if value is None:
                continue

            sections.append(
                escape(label)
                + " — "
                + escape(value)
                + "%<div class='track'>"
                + "<div class='bar' style='width:"
                + str(
                    max(0, min(100, float(value)))
                )
                + "%'></div></div>"
            )

        sections.append("</div>")

    sections.append(
        html_table(metrics)
    )

    sections.append(
        "<p class='muted'>Original baseline uses "
        "different packing settings. Dense versus "
        "hybrid in this run is the matched comparison. "
        "Hit rates are not answer accuracy.</p>"
    )

    sections.append(
        "<h2 id='questions'>Question and Evidence Review</h2>"
    )

    for row in records:

        answer = row["result"]["answer"]

        sections.extend([
            "<div class='card'>",
            "<h3>"
            + escape(row["question_id"])
            + " | "
            + escape(row["method"])
            + "</h3>",
            "<p><b>Question:</b> "
            + escape(row["question"])
            + "</p>",
            "<p><b>Generated answer:</b> "
            + escape(answer["answer"])
            + "</p>",
            "<p>Status: "
            + escape(answer["status"])
            + "</p>",
            "<p><b>Reference answer (evaluation only):</b> "
            + escape(row["reference_answer"])
            + "</p>"
        ])

        if row["result"]["error"]:

            sections.append(
                "<p class='warn'>Error: "
                + escape(
                    row["result"]["error"]
                )
                + "</p>"
            )

        sections.append(
            "<h4>Resolved citations</h4>"
        )

        if not row["resolved_citations"]:

            sections.append(
                "<p>No citations.</p>"
            )

        for source in row["resolved_citations"]:

            sections.append(
                "<p>"
                + escape(source["source_id"])
                + " | "
                + escape(source["title"])
                + " | PDF page "
                + escape(source["pdf_page"])
                + "</p>"
            )

        sections.append(
            "<details><summary>Retrieval and packing "
            "diagnostics</summary><pre>"
            + escape(
                json.dumps(
                    {
                        "hit_at_5": row["gold_at_5"],
                        "hit_at_10": row["gold_at_10"],
                        "hit_at_20": row["gold_at_20"],
                        "packing": row["packing_decisions"]
                    },
                    indent=2
                )
            )
            + "</pre></details>"
        )

        included_ids = {
            item["chunk_id"]
            for item in row["packed_passages"]
        }

        sections.append(
            "<details><summary>Retrieved PDF passages"
            "</summary>"
        )

        for passage in row["retrieved_passages"]:

            included = (
                passage["chunk_id"]
                in included_ids
            )

            style = (
                "passage included"
                if included
                else "passage"
            )

            url = passage.get(
                "source_url",
                ""
            )

            sections.extend([
                "<div class='" + style + "'>",
                "<h4>Rank "
                + escape(passage["rank"])
                + " | "
                + escape(passage["document_id"])
                + " | PDF page "
                + escape(passage["page_number"])
                + "</h4>",
                "<p><b>"
                + escape(passage["title"])
                + "</b></p>",
                "<p>"
                + (
                    "Included in LLM context"
                    if included
                    else "Retrieved only"
                )
                + "</p>",
                "<p>Dense rank: "
                + escape(passage["dense_rank"])
                + " | BM25 rank: "
                + escape(passage["bm25_rank"])
                + " | RRF: "
                + escape(
                    round(
                        passage["rrf_score"] or 0,
                        7
                    )
                )
                + "</p>",
                "<p>Chunk: "
                + escape(passage["chunk_id"])
                + "</p>",
                "<p>"
                + escape(passage["text"])
                + "</p>"
            ])

            if url.startswith(
                ("https://", "http://")
            ):

                sections.append(
                    "<a target='_blank' "
                    "rel='noopener noreferrer' href='"
                    + escape(url)
                    + "'>Open source PDF</a>"
                )

            sections.append("</div>")

        sections.append(
            "</details></div>"
        )

    sections.append(
        "<h2 id='summary'>Execution Summary</h2><pre>"
        + escape(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            )
        )
        + "</pre></main></body></html>"
    )

    Path(path).write_text(
        "".join(sections),
        encoding="utf-8"
    )


# ==========================================================
# CONTROLLED TESTS
# ==========================================================

def tests():

    fused = reciprocal_rank_fusion(
        [1, 2, 3],
        [2, 4, 5]
    )

    single = reciprocal_rank_fusion(
        [4, 7],
        []
    )

    base_text = " ".join(
        ["security"] * 25
    )

    samples = [
        {
            "chunk_id": "short",
            "rank": 1,
            "text": "short"
        },
        {
            "chunk_id": "oversized",
            "rank": 2,
            "text": " ".join(
                ["large"] * 500
            )
        },
        {
            "chunk_id": "valid",
            "rank": 3,
            "text": base_text
        },
        {
            "chunk_id": "duplicate",
            "rank": 4,
            "text": base_text
        },
        {
            "chunk_id": "another",
            "rank": 5,
            "text": " ".join(
                ["privacy"] * 25
            )
        }
    ]

    packed, decisions = select_passages(
        samples,
        lambda rows: sum(
            len(row["text"])
            for row in rows
        ) <= 600
    )

    decision_map = {
        row["chunk_id"]: row["decision"]
        for row in decisions
    }

    limited, _ = select_passages(
        samples,
        lambda rows: True,
        max_passages=1
    )

    checks = {
        "rrf_shared_candidate_promoted":
            fused[0][0] == 2,

        "rrf_exact_formula":
            math.isclose(
                dict(fused)[2],
                1 / 62 + 1 / 61
            ),

        "rrf_union_preserved":
            set(dict(fused))
            == {1, 2, 3, 4, 5},

        "empty_lexical_preserves_dense":
            [row for row, _ in single]
            == [4, 7],

        "empty_rankings_supported":
            reciprocal_rank_fusion([], []) == [],

        "short_fragment_skipped":
            decision_map["short"]
            == "short_fragment",

        "oversized_context_skipped":
            decision_map["oversized"]
            == "context_budget",

        "later_passage_recovered":
            decision_map["valid"]
            == "included",

        "duplicate_context_skipped":
            decision_map["duplicate"]
            == "duplicate_text",

        "source_text_preserved":
            packed[0]["text"] == base_text,

        "passage_limit_enforced":
            len(limited) == 1,

        "zero_denominator_supported":
            percentage(0, 0) is None,

        "canonical_abstention":
            abstain() == {
                "status": "abstain",
                "answer": "Insufficient evidence.",
                "citations": []
            },

        "normalization_preserves_content":
            text_key("Security  Risk")
            == text_key("security risk")
    }

    print("\nCONTROLLED TESTS")

    for label, passed in checks.items():

        print(
            "PASS" if passed else "FAIL",
            "-",
            label
        )

    require(
        all(checks.values()),
        "Controlled tests failed"
    )

    return checks


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    start = time.perf_counter()

    print("=" * 60)

    print("DOCUMIND AI")

    print("STEP 21 - HYBRID RAG")

    print("=" * 60)

    checks = tests()

    print("\nVerifying Step 20 baseline...")

    baseline = load_baseline()

    print("\nLoading verified dense index...")

    artifacts = basic.load_artifacts()

    require(
        len(artifacts["metadata"])
        == EXPECTED_ROWS,
        "Dense metadata count mismatch"
    )

    print("\nValidating BM25 index and row mapping...")

    lexical_index, tracked = (
        load_bm25_artifacts(
            artifacts["metadata"]
        )
    )

    # Track the existing dense index files.

    dense_store = (
        ROOT / "data" / "indexes" / "faiss"
        / "run_20261225_151750_675402"
    )

    vector_manifest = (
        dense_store / "index_manifest.json"
    )

    tracked[vector_manifest] = sha256(
        vector_manifest
    )

    manifest_data = read_json(
        vector_manifest
    )

    dense_entry = next(
        row
        for row in manifest_data["indexes"]
        if row["index_id"]
        == "minilm_fixed_words"
    )

    for name in (
        "index",
        "metadata",
        "source_vector"
    ):

        path = ROOT / dense_entry[name + "_path"]

        expected = dense_entry[name + "_sha256"]

        require(
            sha256(path) == expected,
            f"Dense {name} hash mismatch"
        )

        tracked[path] = expected

    frozen = Path(llm.EVALUATION)

    for name in (
        "development.jsonl",
        "heldout_test.jsonl",
        "review_decisions.json"
    ):

        path = frozen / name

        require(
            path.is_file(),
            f"Missing frozen artifact: {name}"
        )

        # Held-out bytes are hashed only.
        # Questions are never parsed or evaluated.

        tracked[path] = sha256(path)

    tracked[
        BASELINE_RUN / "basic_rag_summary.json"
    ] = sha256(
        BASELINE_RUN / "basic_rag_summary.json"
    )

    print("\nLoading development questions...")

    questions, frozen_summary = (
        llm.load_development()
    )

    require(
        len(questions) == 8,
        "Unexpected development dataset size"
    )

    require(
        all(
            row["split"] == "dev"
            for row in questions
        ),
        "Non-development question detected"
    )

    require(
        sum(
            bool(row["answerable"])
            for row in questions
        ) == 6,
        "Unexpected answerable question count"
    )

    print("\nLoading local MiniLM encoder...")

    encoder = basic.load_encoder(
        artifacts
    )

    session = llm.create_session()

    initial_model = llm.get_model_info(
        session
    )

    model_digest = initial_model["digest"]

    require(
        model_digest == artifacts["llm_digest"],
        "Unexpected Ollama model digest"
    )

    print("\nModel:", MODEL)

    print("Model digest:", model_digest)

    print("\nRunning matched development experiment...")

    records = []

    retrieval_rows = []

    query_metrics = []

    for number, question in enumerate(
        questions,
        start=1
    ):

        print(
            f"\n[{number}/{len(questions)}]",
            question["question_id"],
            question["question"]
        )

        rankings, timing = retrieve_candidates(
            artifacts,
            lexical_index,
            encoder,
            question["question"]
        )

        # Alternate execution order to reduce
        # systematic warm-up ordering bias.

        methods = (
            ["dense", "hybrid"]
            if number % 2
            else ["hybrid", "dense"]
        )

        for method in methods:

            row = evaluate_question(
                session,
                question,
                method,
                rankings[method],
                timing
            )

            records.append(row)

            query_metrics.append({
                "question_id": row["question_id"],
                "method": method,
                "category": row["category"],
                "answerable": row["answerable"],
                "status": row["result"]["answer"]["status"],
                "gold_at_5": (
                    row["gold_at_5"]["all_spans_retrieved"]
                ),
                "gold_at_10": (
                    row["gold_at_10"]["all_spans_retrieved"]
                ),
                "gold_at_20": (
                    row["gold_at_20"]["all_spans_retrieved"]
                ),
                "gold_packed": (
                    row["gold_at_20"]["all_spans_packed"]
                ),
                "packed_passages": len(
                    row["packed_passages"]
                ),
                "status_match": row["status_match"],
                "seconds": (
                    row["packing_generation_seconds"]
                ),
                "error": row["result"]["error"]
            })

            packed_ids = {
                item["chunk_id"]
                for item in row["packed_passages"]
            }

            for passage in row["retrieved_passages"]:

                retrieval_rows.append({
                    "question_id": row["question_id"],
                    "method": method,
                    "rank": passage["rank"],
                    "chunk_id": passage["chunk_id"],
                    "document_id": passage["document_id"],
                    "pdf_page": passage["page_number"],
                    "dense_rank": passage["dense_rank"],
                    "bm25_rank": passage["bm25_rank"],
                    "cosine_score": passage["cosine_score"],
                    "bm25_score": passage["bm25_score"],
                    "rrf_score": passage["rrf_score"],
                    "included_in_context": (
                        passage["chunk_id"]
                        in packed_ids
                    ),
                    "source_url": passage["source_url"]
                })

    dense = aggregate(
        records,
        "dense"
    )

    hybrid = aggregate(
        records,
        "hybrid"
    )

    metrics = [
        dense,
        hybrid
    ]

    require(
        len(records) == 16,
        "Incomplete matched experiment"
    )

    require(
        all(
            len([
                row
                for row in records
                if row["question_id"]
                == question["question_id"]
            ]) == 2
            for question in questions
        ),
        "Incomplete question pairing"
    )

    print("\nReverifying original artifacts...")

    unchanged = all(
        sha256(path) == expected
        for path, expected
        in tracked.items()
    )

    require(
        unchanged,
        "Original artifact modification detected"
    )

    final_model = llm.get_model_info(
        session
    )

    digest_unchanged = (
        final_model["digest"]
        == model_digest
    )

    require(
        digest_unchanged,
        "Ollama model changed during evaluation"
    )

    errors = (
        dense["errors"]
        + hybrid["errors"]
    )

    stage_passed = (
        errors == 0
        and unchanged
        and digest_unchanged
        and hybrid["questions"] == 8
        and dense["questions"] == 8
        and hybrid["generation_calls"] > 0
        and dense["generation_calls"] > 0
    )

    original_baseline = {
        "method": "original_step20",
        "questions": baseline["processed_questions"],
        "answerable": (
            baseline["answerable_development_questions"]
        ),
        "answered": baseline["answered"],
        "abstained": baseline["abstained"],
        "gold_hit_at_5_pct": (
            baseline["all_span_hit_at_5_pct"]
        ),
        "all_gold_spans_packed": (
            baseline["all_gold_spans_in_packed_context"]
        ),
        "gold_packed_pct": percentage(
            baseline["all_gold_spans_in_packed_context"],
            baseline["answerable_development_questions"]
        ),
        "status_matches": (
            baseline["development_status_matches"]
        )
    }

    summary = {
        "project": "DocuMind AI",
        "step": 21,
        "documents": 15,
        "indexed_chunks": EXPECTED_ROWS,
        "strategy": STRATEGY,
        "dense_embedding_model": (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        "keyword_model": "BM25 Okapi",
        "fusion": "Reciprocal Rank Fusion",
        "rrf_constant": RRF_K,
        "retrieval_candidates_per_method": CANDIDATE_K,
        "max_context_passages": MAX_PASSAGES,
        "minimum_context_passage_words": MIN_PASSAGE_WORDS,
        "context_size": CONTEXT_SIZE,
        "prompt_byte_budget": PROMPT_BYTE_BUDGET,
        "llm_model": MODEL,
        "model_digest": model_digest,
        "development_questions": len(questions),
        "matched_experiments": len(records),
        "original_step20_baseline": original_baseline,
        "matched_comparison_metrics": metrics,
        "hybrid_vs_dense_hit5_gain_pp": round(
            hybrid["gold_hit_at_5_pct"]
            - dense["gold_hit_at_5_pct"],
            4
        ),
        "hybrid_vs_dense_packed_gain_pp": round(
            hybrid["gold_packed_pct"]
            - dense["gold_packed_pct"],
            4
        ),
        "execution_errors": errors,
        "same_generation_configuration": True,
        "same_context_packing_policy": True,
        "dense_bm25_row_mapping_verified": True,
        "bm25_postings_reconstructed": True,
        "original_artifacts_preserved": unchanged,
        "model_digest_unchanged": digest_unchanged,
        "heldout_questions_used": 0,
        "reference_answers_sent_to_generator": False,
        "gold_evidence_sent_to_generator": False,
        "ocr_retrieval_enabled": False,
        "table_cell_retrieval_enabled": False,
        "context_text_truncated_by_packer": False,
        "prompt_budget_method": (
            "Conservative UTF-8 byte estimate, "
            "not exact model tokenization"
        ),
        "independent_semantic_accuracy_evaluated": False,
        "citation_entailment_independently_verified": False,
        "final_strategy_selected": False,
        "controlled_tests": checks,
        "stage_passed": stage_passed,
        "status": (
            "HYBRID_RAG_IMPLEMENTATION_PASSED"
            if stage_passed
            else "REVIEW_REQUIRED"
        ),
        "scope": (
            "Development-only matched dense/hybrid "
            "experiment. Exact reviewed source-span "
            "coverage and status matches are diagnostics, "
            "not semantic answer accuracy."
        ),
        "processing_seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    run = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    out = OUTPUT / run

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    save_jsonl(
        out / "hybrid_rag_results.jsonl",
        records
    )

    save_csv(
        out / "hybrid_comparison_metrics.csv",
        metrics
    )

    save_csv(
        out / "hybrid_query_metrics.csv",
        query_metrics
    )

    save_csv(
        out / "hybrid_retrieval_results.csv",
        retrieval_rows
    )

    save_json(
        out / "hybrid_rag_summary.json",
        summary
    )

    build_dashboard(
        out / "hybrid_rag_dashboard.html",
        records,
        metrics,
        summary
    )

    print("\n" + "=" * 60)

    print("STEP 21 HYBRID RAG SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", out)

    if stage_passed:

        print("STEP 21 EXECUTION FINISHED")

    else:

        print("STEP 21 REVIEW REQUIRED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            tests()

            print(
                "\nALL CONTROLLED TESTS PASSED"
            )

        else:

            main()

    except Exception as exc:

        print(
            "\nSTEP 21 STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)