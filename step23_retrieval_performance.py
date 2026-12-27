import argparse
import html
import json
import sys
import time

from datetime import datetime
from pathlib import Path

import numpy as np

import step17_bm25_keyword_search as bm25
import step19_llm_integration as llm
import step20_basic_rag as basic
import step21_hybrid_rag as hybrid
import step22_advanced_rag as advanced


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "retrieval_performance"

PREVIOUS_RUN = (
    ROOT / "outputs/advanced_rag"
    / "run_20261225_194630_284842"
)

METHODS = (
    "dense",
    "bm25",
    "hybrid",
    "reranked"
)

TOP_K = 20

K_VALUES = (1, 3, 5, 10, 20)

REPEATS = 3

EXPECTED_ROWS = 10442

require = hybrid.require
read_json = hybrid.read_json
read_jsonl = hybrid.read_jsonl
save_json = hybrid.save_json
save_jsonl = hybrid.save_jsonl
save_csv = hybrid.save_csv
sha256 = hybrid.sha256


# ==========================================================
# METRIC FUNCTIONS
# ==========================================================

def rank_metrics(first_ranks, k):

    require(
        k > 0,
        "Invalid evaluation K"
    )

    if not first_ranks:

        return None

    hits = [
        rank
        for rank in first_ranks
        if rank is not None
        and 1 <= rank <= k
    ]

    relevant_count = len(
        first_ranks
    )

    retrieved_count = len(
        hits
    )

    first_relevant = (
        min(hits)
        if hits
        else None
    )

    complete = (
        retrieved_count
        == relevant_count
    )

    completion_rank = (
        max(hits)
        if complete
        else None
    )

    return {
        "required_spans": relevant_count,
        "retrieved_spans": retrieved_count,
        "any_hit": int(bool(hits)),
        "complete_hit": int(complete),
        "span_recall": (
            retrieved_count
            / relevant_count
        ),
        "reciprocal_rank": (
            1.0 / first_relevant
            if first_relevant
            else 0.0
        ),
        "completion_reciprocal_rank": (
            1.0 / completion_rank
            if completion_rank
            else 0.0
        )
    }


def evaluate_ranking(
    evidence,
    candidates
):

    if not evidence:

        return {
            "first_ranks": [],
            "metrics": {}
        }

    # Uses verified document ID, source hash,
    # page, run offsets and exact source text.

    diagnostics = basic.gold_diagnostics(
        evidence,
        candidates,
        []
    )

    first_ranks = [
        detail["first_hit_rank"]
        for detail in diagnostics["details"]
    ]

    require(
        len(first_ranks) == len(evidence),
        "Evidence evaluation count mismatch"
    )

    metrics = {
        str(k): rank_metrics(
            first_ranks,
            k
        )
        for k in K_VALUES
    }

    return {
        "first_ranks": first_ranks,
        "metrics": metrics,
        "details": diagnostics["details"]
    }


# ==========================================================
# RETRIEVAL BENCHMARK
# ==========================================================

def retrieve_all(
    question,
    artifacts,
    lexical_index,
    encoder,
    tokenizer,
    reranker
):

    # Dense embedding time

    started = time.perf_counter()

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

    encode_ms = (
        time.perf_counter()
        - started
    ) * 1000

    require(
        vector.shape == (1, 384),
        "Invalid query vector shape"
    )

    require(
        np.isfinite(vector).all(),
        "Nonfinite query vector"
    )

    require(
        abs(
            float(np.linalg.norm(vector))
            - 1.0
        ) < 1e-4,
        "Query vector is not normalized"
    )

    # FAISS search time

    started = time.perf_counter()

    dense_scores, dense_ids = (
        artifacts["index"].search(
            vector,
            TOP_K
        )
    )

    dense_ms = (
        time.perf_counter()
        - started
    ) * 1000

    # Integrity verification is deliberately
    # excluded from search latency.

    basic.vector_stage.verify_search(
        artifacts["vectors"],
        vector[0],
        dense_scores[0],
        dense_ids[0],
        TOP_K
    )

    dense_rows = [
        int(value)
        for value in dense_ids[0]
    ]

    dense_lookup = {
        int(row): float(score)
        for row, score in zip(
            dense_ids[0],
            dense_scores[0]
        )
    }

    # BM25 tokenization and search time

    started = time.perf_counter()

    lexical_results = bm25.search(
        lexical_index,
        question,
        TOP_K
    )

    bm25_ms = (
        time.perf_counter()
        - started
    ) * 1000

    lexical_rows = [
        int(row)
        for row, score in lexical_results
    ]

    lexical_lookup = {
        int(row): float(score)
        for row, score in lexical_results
    }

    # Reciprocal rank fusion time

    started = time.perf_counter()

    fused = hybrid.reciprocal_rank_fusion(
        dense_rows,
        lexical_rows
    )

    hybrid_rows = [
        int(row)
        for row, score in fused[:TOP_K]
    ]

    fusion_ms = (
        time.perf_counter()
        - started
    ) * 1000

    fused_lookup = dict(fused)

    def make_passages(row_ids, method):

        results = []

        for rank, row_id in enumerate(
            row_ids,
            start=1
        ):

            passage = dict(
                artifacts["metadata"][row_id]
            )

            passage.update({
                "rank": rank,
                "row_index": row_id,
                "retrieval_method": method,
                "cosine_score": dense_lookup.get(
                    row_id
                ),
                "bm25_score": lexical_lookup.get(
                    row_id
                ),
                "rrf_score": fused_lookup.get(
                    row_id
                )
            })

            results.append(passage)

        require(
            len({
                row["chunk_id"]
                for row in results
            }) == len(results),
            "Duplicate retrieved chunk IDs"
        )

        return results

    dense_passages = make_passages(
        dense_rows,
        "dense"
    )

    bm25_passages = make_passages(
        lexical_rows,
        "bm25"
    )

    hybrid_passages = make_passages(
        hybrid_rows,
        "hybrid"
    )

    # Cross-Encoder reranking time

    started = time.perf_counter()

    reranked, reranking_diagnostics = (
        advanced.rerank(
            tokenizer,
            reranker,
            question,
            hybrid_passages
        )
    )

    rerank_ms = (
        time.perf_counter()
        - started
    ) * 1000

    require(
        {
            row["chunk_id"]
            for row in reranked
        } == {
            row["chunk_id"]
            for row in hybrid_passages
        },
        "Reranker candidate membership changed"
    )

    rankings = {
        "dense": dense_passages,
        "bm25": bm25_passages,
        "hybrid": hybrid_passages,
        "reranked": reranked
    }

    times = {
        "dense": (
            encode_ms
            + dense_ms
        ),
        "bm25": bm25_ms,
        "hybrid": (
            encode_ms
            + dense_ms
            + bm25_ms
            + fusion_ms
        ),
        "reranked": (
            encode_ms
            + dense_ms
            + bm25_ms
            + fusion_ms
            + rerank_ms
        )
    }

    components = {
        "query_encoding_ms": encode_ms,
        "faiss_search_ms": dense_ms,
        "bm25_search_ms": bm25_ms,
        "rrf_fusion_ms": fusion_ms,
        "cross_encoder_ms": rerank_ms
    }

    return (
        rankings,
        times,
        components,
        reranking_diagnostics
    )


def ranking_signature(rankings):

    return {
        method: [
            row["chunk_id"]
            for row in rankings[method]
        ]
        for method in METHODS
    }


# ==========================================================
# AGGREGATE METRICS
# ==========================================================

def mean(values):

    return (
        float(np.mean(values))
        if values
        else None
    )


def average_pct(values):

    value = mean(values)

    return (
        round(value * 100, 4)
        if value is not None
        else None
    )


def aggregate(
    rows,
    method,
    k,
    category=None
):

    selected = [
        row
        for row in rows
        if row["method"] == method
        and row["k"] == k
        and row["answerable"]
        and (
            category is None
            or row["category"] == category
        )
    ]

    n = len(selected)

    if not n:

        return None

    total_required = sum(
        row["required_spans"]
        for row in selected
    )

    total_retrieved = sum(
        row["retrieved_spans"]
        for row in selected
    )

    return {
        "method": method,
        "k": k,
        "category": category or "all_answerable",
        "answerable_queries": n,
        "queries_with_any_hit": sum(
            row["any_hit"]
            for row in selected
        ),
        "queries_with_complete_hit": sum(
            row["complete_hit"]
            for row in selected
        ),
        "hit_rate_pct": average_pct([
            row["any_hit"]
            for row in selected
        ]),
        "complete_hit_pct": average_pct([
            row["complete_hit"]
            for row in selected
        ]),
        "macro_span_recall_pct": average_pct([
            row["span_recall"]
            for row in selected
        ]),
        "micro_span_recall_pct": round(
            100 * total_retrieved
            / total_required,
            4
        ),
        "mrr": round(
            mean([
                row["reciprocal_rank"]
                for row in selected
            ]),
            6
        ),
        "completion_mrr": round(
            mean([
                row["completion_reciprocal_rank"]
                for row in selected
            ]),
            6
        ),
        "required_spans": total_required,
        "retrieved_spans": total_retrieved
    }


# ==========================================================
# UPSTREAM VALIDATION
# ==========================================================

def validate_previous():

    summary_path = (
        PREVIOUS_RUN
        / "advanced_rag_summary.json"
    )

    result_path = (
        PREVIOUS_RUN
        / "advanced_rag_results.jsonl"
    )

    summary = read_json(
        summary_path
    )

    require(
        summary["stage_passed"] is True,
        "Step 22 implementation gate failed"
    )

    require(
        summary["substep"] == "22A",
        "Expected Step 22A correction"
    )

    require(
        summary["indexed_chunks"]
        == EXPECTED_ROWS,
        "Upstream indexed chunk mismatch"
    )

    require(
        summary["heldout_questions_used"] == 0,
        "Unexpected held-out use"
    )

    prior = read_jsonl(
        result_path
    )

    require(
        len(prior) == 16,
        "Incomplete prior experiment"
    )

    old_rankings = {
        (
            row["question_id"],
            row["method"]
        ): [
            item["chunk_id"]
            for item
            in row["retrieved_passages"]
        ]
        for row in prior
    }

    return summary, old_rankings, {
        summary_path: sha256(summary_path),
        result_path: sha256(result_path)
    }


# ==========================================================
# CONTROLLED TESTS
# ==========================================================

def tests():

    exact = rank_metrics(
        [1],
        5
    )

    missing = rank_metrics(
        [None],
        5
    )

    partial = rank_metrics(
        [2, None],
        5
    )

    complete = rank_metrics(
        [2, 4],
        5
    )

    late = rank_metrics(
        [7],
        5
    )

    same_chunk = rank_metrics(
        [1, 1],
        5
    )

    checks = {
        "rank1_full_hit":
            exact["complete_hit"] == 1,

        "rank1_mrr":
            exact["reciprocal_rank"] == 1.0,

        "missing_evidence":
            missing["any_hit"] == 0,

        "missing_evidence_zero_mrr":
            missing["reciprocal_rank"] == 0,

        "partial_multi_document_hit":
            partial["any_hit"] == 1
            and partial["complete_hit"] == 0,

        "partial_span_recall":
            partial["span_recall"] == 0.5,

        "complete_multi_document_hit":
            complete["complete_hit"] == 1,

        "complete_span_recall":
            complete["span_recall"] == 1.0,

        "first_relevant_rank":
            complete["reciprocal_rank"] == 0.5,

        "completion_rank":
            complete[
                "completion_reciprocal_rank"
            ] == 0.25,

        "outside_top_k_excluded":
            late["any_hit"] == 0,

        "unanswerable_not_scored":
            rank_metrics([], 5) is None,

        "multiple_spans_in_same_chunk":
            same_chunk["complete_hit"] == 1,

        "top_k_monotonicity":
            rank_metrics([2, 6], 3)["span_recall"]
            <= rank_metrics([2, 6], 10)["span_recall"]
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
        "Retrieval metric tests failed"
    )

    return checks


# ==========================================================
# DASHBOARD
# ==========================================================

def esc(value):

    return html.escape(
        str(value)
    )


def dashboard(
    path,
    metrics,
    latency,
    query_results,
    summary
):

    colors = {
        "dense": "#60a5fa",
        "bm25": "#f59e0b",
        "hybrid": "#a78bfa",
        "reranked": "#2dd4bf"
    }

    css = """
    *{box-sizing:border-box}
    body{
        margin:0;
        font-family:Segoe UI,Arial,sans-serif;
        background:#0b1120;
        color:#e2e8f0
    }
    main{
        max-width:1450px;
        margin:auto;
        padding:30px
    }
    h1{color:#67e8f9;font-size:34px}
    h2{margin-top:36px;color:#bae6fd}
    a{color:#67e8f9}
    .grid{
        display:grid;
        grid-template-columns:
        repeat(auto-fit,minmax(200px,1fr));
        gap:15px
    }
    .card{
        padding:20px;
        border:1px solid #334155;
        background:#172236;
        border-radius:12px;
        margin:12px 0
    }
    .value{
        font-size:34px;
        color:#5eead4;
        font-weight:bold
    }
    .track{
        background:#334155;
        height:14px;
        border-radius:7px;
        overflow:hidden;
        margin:8px 0 20px
    }
    .bar{height:100%}
    .scroll{overflow-x:auto}
    table{
        border-collapse:collapse;
        width:100%;
        font-size:14px
    }
    th,td{
        padding:12px;
        border-bottom:1px solid #334155;
        text-align:left
    }
    th{background:#25364c}
    details{
        padding:14px;
        border-radius:8px;
        margin:12px 0;
        background:#1c293d
    }
    summary{cursor:pointer}
    pre{
        white-space:pre-wrap;
        overflow-wrap:anywhere
    }
    .muted{color:#94a3b8}
    p{line-height:1.6}
    """

    parts = [
        "<!DOCTYPE html>",
        "<html lang='en'><head>",
        "<meta charset='utf-8'>",
        "<meta name='viewport' "
        "content='width=device-width,initial-scale=1'>",
        "<title>DocuMind AI | Retrieval Performance</title>",
        "<style>" + css + "</style>",
        "</head><body><main>",
        "<h1>DOCUMIND AI | Retrieval Performance</h1>",
        "<p class='muted'>Development benchmark. "
        "Exact reference-span coverage, "
        "not independent semantic accuracy.</p>",
        "<div class='grid'>"
    ]

    for label, value in [
        ("Indexed chunks", EXPECTED_ROWS),
        ("Retrieval methods", len(METHODS)),
        (
            "Development questions",
            summary["development_questions"]
        ),
        (
            "Benchmark executions",
            summary["method_executions"]
        ),
        ("LLM generation calls", 0)
    ]:

        parts.append(
            "<div class='card'>"
            + esc(label)
            + "<div class='value'>"
            + esc(value)
            + "</div></div>"
        )

    parts.append("</div>")

    parts.append(
        "<h2>Complete Evidence Hit@5</h2>"
    )

    for row in metrics:

        if (
            row["k"] == 5
            and row["category"] == "all_answerable"
        ):

            value = row["complete_hit_pct"]

            parts.append(
                "<div class='card'>"
                + esc(row["method"].upper())
                + " — "
                + esc(value)
                + "%<div class='track'>"
                + "<div class='bar' style='width:"
                + str(value)
                + "%;background:"
                + colors[row["method"]]
                + "'></div></div></div>"
            )

    parts.append(
        "<h2>Complete Evidence Hit@K</h2>"
    )

    for k in K_VALUES:

        parts.append(
            "<div class='card'><h3>"
            f"Top {k}</h3>"
        )

        for row in metrics:

            if (
                row["k"] != k
                or row["category"]
                != "all_answerable"
            ):

                continue

            value = row["complete_hit_pct"]

            parts.append(
                esc(row["method"].upper())
                + " — "
                + esc(value)
                + "%<div class='track'>"
                + "<div class='bar' style='width:"
                + str(value)
                + "%;background:"
                + colors[row["method"]]
                + "'></div></div>"
            )

        parts.append("</div>")

    parts.append(
        "<h2>All Retrieval Metrics</h2>"
    )

    parts.append(
        hybrid.html_table(metrics)
    )

    parts.append(
        "<h2>Retrieval Latency</h2>"
    )

    parts.append(
        hybrid.html_table(latency)
    )

    parts.append(
        "<p class='muted'>Latency is based on "
        "three repeated executions per question. "
        "Dense includes encoding and FAISS search. "
        "Hybrid adds BM25 and rank fusion. "
        "Advanced adds Cross-Encoder time. "
        "Integrity audits and LLM calls are excluded.</p>"
    )

    parts.append(
        "<h2>Question-wise Evidence Results</h2>"
    )

    for row in query_results:

        parts.extend([
            "<div class='card'>",
            "<h3>"
            + esc(row["question_id"])
            + "</h3>",
            "<p>"
            + esc(row["question"])
            + "</p>",
            "<p>Category: "
            + esc(row["category"])
            + "</p>"
        ])

        if not row["answerable"]:

            parts.append(
                "<p>Unanswerable question. "
                "No reference-span recall score.</p>"
            )

        for method, result in row[
            "methods"
        ].items():

            parts.append(
                "<details><summary>"
                + esc(method.upper())
                + " | Reference ranks: "
                + esc(result["first_ranks"])
                + "</summary>"
            )

            parts.append(
                "<pre>"
                + esc(
                    json.dumps(
                        result["metrics"],
                        indent=2
                    )
                )
                + "</pre>"
            )

            for item in result[
                "retrieved_passages"
            ][:5]:

                parts.append(
                    "<p><b>Rank "
                    + esc(item["rank"])
                    + " | "
                    + esc(item["document_id"])
                    + " | PDF page "
                    + esc(item["page_number"])
                    + "</b></p><p>"
                    + esc(item["text"])
                    + "</p>"
                )

                url = item.get(
                    "source_url",
                    ""
                )

                if url.startswith(
                    ("https://", "http://")
                ):

                    parts.append(
                        "<a href='"
                        + esc(url)
                        + "' target='_blank' "
                        "rel='noopener noreferrer'>"
                        "Open source PDF</a>"
                    )

            parts.append(
                "</details>"
            )

        parts.append("</div>")

    parts.append(
        "<h2>Execution Summary</h2>"
        "<pre>"
        + esc(
            json.dumps(
                summary,
                indent=2
            )
        )
        + "</pre></main></body></html>"
    )

    path.write_text(
        "".join(parts),
        encoding="utf-8"
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    started = time.perf_counter()

    print("=" * 60)

    print("DOCUMIND AI")

    print("STEP 23 - RETRIEVAL PERFORMANCE TESTING")

    print("=" * 60)

    checks = tests()

    print("\nValidating Step 22A...")

    prior, old_rankings, tracked = (
        validate_previous()
    )

    print("\nLoading verified indexes...")

    artifacts = basic.load_artifacts()

    require(
        len(artifacts["metadata"])
        == EXPECTED_ROWS,
        "Unexpected index size"
    )

    lexical_index, bm25_tracked = (
        hybrid.load_bm25_artifacts(
            artifacts["metadata"]
        )
    )

    tracked.update(
        bm25_tracked
    )

    tracked.update(
        advanced.track_dense_artifacts()
    )

    tracked.update(
        advanced.verify_model()
    )

    frozen = Path(
        llm.EVALUATION
    )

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

        # Held-out dataset is hashed only.

        tracked[path] = sha256(path)

    questions, frozen_summary = (
        llm.load_development()
    )

    require(
        len(questions) == 8,
        "Unexpected development size"
    )

    require(
        all(
            row["split"] == "dev"
            for row in questions
        ),
        "Held-out evaluation is not permitted"
    )

    require(
        sum(
            bool(row["answerable"])
            for row in questions
        ) == 6,
        "Unexpected answerable count"
    )

    encoder = basic.load_encoder(
        artifacts
    )

    tokenizer, reranker, parameters = (
        advanced.load_reranker()
    )

    smoke = advanced.smoke_test(
        tokenizer,
        reranker
    )

    print("\nWarming up retrieval components...")

    retrieve_all(
        "General document information",
        artifacts,
        lexical_index,
        encoder,
        tokenizer,
        reranker
    )

    query_results = []

    metric_rows = []

    retrieval_rows = []

    latency_rows = []

    replay_matches = {
        "hybrid": 0,
        "reranked": 0
    }

    print("\nRunning retrieval benchmark...")

    for number, question in enumerate(
        questions,
        start=1
    ):

        qid = question["question_id"]

        print(
            f"\n[{number}/{len(questions)}]",
            qid,
            question["question"],
            flush=True
        )

        first_rankings = None

        first_signature = None

        for repeat in range(
            1,
            REPEATS + 1
        ):

            rankings, timings, components, diagnostics = (
                retrieve_all(
                    question["question"],
                    artifacts,
                    lexical_index,
                    encoder,
                    tokenizer,
                    reranker
                )
            )

            signature = ranking_signature(
                rankings
            )

            if first_rankings is None:

                first_rankings = rankings

                first_signature = signature

            else:

                require(
                    signature == first_signature,
                    f"Ranking not reproducible: {qid}"
                )

            for method in METHODS:

                latency_rows.append({
                    "question_id": qid,
                    "method": method,
                    "repeat": repeat,
                    "retrieval_ms": round(
                        timings[method],
                        4
                    ),
                    **{
                        key: round(value, 4)
                        for key, value
                        in components.items()
                    }
                })

        result = {
            "question_id": qid,
            "question": question["question"],
            "category": question["category"],
            "answerable": question["answerable"],
            "methods": {}
        }

        evidence = question.get(
            "evidence",
            []
        )

        require(
            bool(evidence)
            == bool(question["answerable"]),
            "Answerability/evidence mismatch"
        )

        for method in METHODS:

            candidates = first_rankings[
                method
            ]

            evaluated = evaluate_ranking(
                evidence,
                candidates
            )

            evaluated[
                "retrieved_passages"
            ] = candidates

            result["methods"][
                method
            ] = evaluated

            if method in replay_matches:

                replay_matches[method] += int(
                    first_signature[method]
                    == old_rankings[(qid, method)]
                )

            for k in K_VALUES:

                values = evaluated[
                    "metrics"
                ].get(str(k))

                metric_rows.append({
                    "question_id": qid,
                    "method": method,
                    "category": question["category"],
                    "answerable": question["answerable"],
                    "k": k,
                    **(
                        values
                        if values is not None
                        else {}
                    )
                })

            for candidate in candidates:

                retrieval_rows.append({
                    "question_id": qid,
                    "method": method,
                    "rank": candidate["rank"],
                    "chunk_id": candidate["chunk_id"],
                    "document_id": candidate["document_id"],
                    "pdf_page": candidate["page_number"],
                    "cosine_score": candidate.get(
                        "cosine_score"
                    ),
                    "bm25_score": candidate.get(
                        "bm25_score"
                    ),
                    "rrf_score": candidate.get(
                        "rrf_score"
                    ),
                    "reranker_score": candidate.get(
                        "reranker_score"
                    ),
                    "source_url": candidate["source_url"]
                })

            print(
                method,
                "| gold ranks:",
                evaluated["first_ranks"],
                flush=True
            )

        if question["answerable"]:

            require(
                result["methods"]["hybrid"][
                    "metrics"
                ]["20"]["retrieved_spans"]
                ==
                result["methods"]["reranked"][
                    "metrics"
                ]["20"]["retrieved_spans"],
                "Top-20 reference coverage changed"
            )

        query_results.append(
            result
        )

    metrics = []

    categories = sorted({
        row["category"]
        for row in questions
        if row["answerable"]
    })

    for method in METHODS:

        for k in K_VALUES:

            for category in (
                [None] + categories
            ):

                record = aggregate(
                    metric_rows,
                    method,
                    k,
                    category
                )

                if record is not None:

                    metrics.append(record)

    latency_summary = []

    for method in METHODS:

        per_question_medians = []

        all_values = []

        for question in questions:

            qid = question["question_id"]

            values = [
                row["retrieval_ms"]
                for row in latency_rows
                if row["method"] == method
                and row["question_id"] == qid
            ]

            require(
                len(values) == REPEATS,
                "Incomplete repeated benchmark"
            )

            all_values.extend(values)

            per_question_medians.append(
                float(np.median(values))
            )

        latency_summary.append({
            "method": method,
            "questions": len(questions),
            "repeats_per_question": REPEATS,
            "measurements": len(all_values),
            "median_query_latency_ms": round(
                float(
                    np.median(
                        per_question_medians
                    )
                ),
                4
            ),
            "p95_observed_latency_ms": round(
                float(
                    np.percentile(
                        all_values,
                        95
                    )
                ),
                4
            ),
            "mean_observed_latency_ms": round(
                float(
                    np.mean(all_values)
                ),
                4
            )
        })

    require(
        len(latency_rows)
        == len(questions)
        * len(METHODS)
        * REPEATS,
        "Benchmark execution count mismatch"
    )

    require(
        len(metric_rows) == (
            len(questions)
            * len(METHODS)
            * len(K_VALUES)
        ),
        "Metric row count mismatch"
    )

    for method in METHODS:

        selected = sorted(
            [
                row
                for row in metrics
                if row["method"] == method
                and row["category"]
                == "all_answerable"
            ],
            key=lambda row: row["k"]
        )

        for left, right in zip(
            selected,
            selected[1:]
        ):

            require(
                left["complete_hit_pct"]
                <= right["complete_hit_pct"],
                "Complete hit rate must be monotonic"
            )

            require(
                left["macro_span_recall_pct"]
                <= right["macro_span_recall_pct"],
                "Recall must be monotonic"
            )

    unchanged = all(
        sha256(path) == expected
        for path, expected
        in tracked.items()
    )

    require(
        unchanged,
        "Original artifact modification detected"
    )

    summary = {
        "project": "DocuMind AI",
        "step": 23,
        "documents": 15,
        "indexed_chunks": EXPECTED_ROWS,
        "development_questions": len(questions),
        "answerable_questions": 6,
        "unanswerable_questions": 2,
        "retrieval_methods": list(METHODS),
        "evaluated_k_values": list(K_VALUES),
        "repeats_per_question": REPEATS,
        "method_executions": len(latency_rows),
        "query_metric_rows": len(metric_rows),
        "retrieval_result_rows": len(retrieval_rows),
        "compared_metrics": [
            row
            for row in metrics
            if row["category"] == "all_answerable"
        ],
        "latency_summary": latency_summary,
        "previous_ranking_exact_replay": replay_matches,
        "reference_span_relevance_only": True,
        "complete_top20_coverage_verified": True,
        "repeated_rankings_verified": True,
        "monotonicity_verified": True,
        "reranker_smoke_test": smoke,
        "original_artifacts_preserved": unchanged,
        "llm_generation_calls": 0,
        "heldout_questions_used": 0,
        "unanswerable_questions_excluded_from_recall": True,
        "independent_semantic_accuracy_evaluated": False,
        "final_strategy_selected": False,
        "controlled_tests": checks,
        "stage_passed": True,
        "status": "RETRIEVAL_PERFORMANCE_TESTING_PASSED",
        "scope": (
            "Development-only retrieval benchmark. "
            "Relevance is exact reviewed reference "
            "span containment; alternative relevant "
            "passages may not receive credit. "
            "Latency is component-based, excluding "
            "artifact audits and LLM generation."
        ),
        "processing_seconds": round(
            time.perf_counter() - started,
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

    save_csv(
        out / "retrieval_performance_metrics.csv",
        metrics
    )

    save_csv(
        out / "query_level_metrics.csv",
        metric_rows
    )

    save_csv(
        out / "retrieval_rankings.csv",
        retrieval_rows
    )

    save_csv(
        out / "latency_measurements.csv",
        latency_rows
    )

    save_csv(
        out / "latency_summary.csv",
        latency_summary
    )

    save_jsonl(
        out / "retrieval_evaluation_results.jsonl",
        query_results
    )

    save_json(
        out / "retrieval_performance_summary.json",
        summary
    )

    dashboard(
        out / "retrieval_performance_dashboard.html",
        metrics,
        latency_summary,
        query_results,
        summary
    )

    print("\n" + "=" * 60)

    print("STEP 23 RETRIEVAL PERFORMANCE SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", out)

    print("STEP 23 EXECUTION FINISHED")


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
            "\nSTEP 23 STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)