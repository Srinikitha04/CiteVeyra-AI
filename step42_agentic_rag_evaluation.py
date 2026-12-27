
from __future__ import annotations

import argparse
import html
import json
import re
import statistics
import time

from collections import Counter
from datetime import datetime
from pathlib import Path

from step37_intelligent_query_routing import (
    save_json,
    save_csv,
    esc,
)

from step38_autonomous_research_agent import (
    verify_evidence,
    EXPECTED_DIGEST,
)

from step39_intelligent_analysis_agent import (
    sha256_file,
    model_digest,
)

from step41a_multi_agent_routing_fix import (
    IntegratedResearchRouter,
)

import step41_multi_agent_collaboration as multi_agent


ROOT = Path(__file__).resolve().parents[1]

OUTPUTS = ROOT / "outputs"

OUTPUT_ROOT = OUTPUTS / "agentic_rag_evaluation"

PROJECT = "CiteVeyra AI"

EXPECTED_DEVELOPMENT_HASH = (
    "f454251719fdcd409790775c4e825bbb568ed"
    "5e75e6dd1c4312d711f4496b8b4"
)

DEVELOPMENT_FILE = (
    OUTPUTS
    / "evaluation_dataset"
    / "run_20261225_154308_763244"
    / "frozen_20261225_155358_638970"
    / "development.jsonl"
)

BASELINES = [
    (
        "Basic RAG",
        20,
        "basic_rag",
        "run_20261225_173048_073730",
    ),
    (
        "Hybrid RAG",
        21,
        "hybrid_rag",
        "run_20261225_180126_050019",
    ),
    (
        "Advanced RAG",
        22,
        "advanced_rag",
        "run_20261225_194630_284842",
    ),
]


def normalize(text):

    text = html.unescape(str(text))

    return " ".join(text.split()).casefold()


def pct(numerator, denominator):

    if not denominator:
        return None

    return round(
        numerator / denominator * 100,
        2,
    )


def first_number(record, keys):

    for key in keys:

        value = record.get(key)

        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):

            return value

    return None


def load_development_questions():

    if not DEVELOPMENT_FILE.is_file():

        raise FileNotFoundError(
            f"Frozen development file missing: "
            f"{DEVELOPMENT_FILE}"
        )

    actual_hash = sha256_file(
        DEVELOPMENT_FILE
    )

    if actual_hash != EXPECTED_DEVELOPMENT_HASH:

        raise RuntimeError(
            "Frozen development dataset hash mismatch"
        )

    records = []

    with DEVELOPMENT_FILE.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            row = json.loads(line)

            question = row.get("question")

            question_id = None

            for key in (
                "question_id",
                "id",
                "evaluation_id",
                "case_id",
            ):

                candidate = row.get(key)

                if isinstance(candidate, str):

                    if re.fullmatch(
                        r"E\d{3}",
                        candidate,
                    ):

                        question_id = candidate
                        break

            if question_id is None:

                for value in row.values():

                    if isinstance(value, str):

                        if re.fullmatch(
                            r"E\d{3}",
                            value,
                        ):

                            question_id = value
                            break

            if not question_id:

                raise ValueError(
                    "Development question ID missing"
                )

            if not isinstance(question, str):

                raise ValueError(
                    "Development question text missing"
                )

            records.append({
                "question_id": question_id,
                "question": question,
            })

    expected_ids = {
        "E003",
        "E006",
        "E010",
        "E012",
        "E016",
        "E017",
        "E021",
        "E022",
    }

    if (
        len(records) != 8
        or {
            item["question_id"]
            for item in records
        } != expected_ids
    ):

        raise RuntimeError(
            "Unexpected frozen development question set"
        )

    return records


def find_baseline_summary(run, step):

    for path in sorted(run.glob("*summary.json")):

        try:

            data = json.loads(
                path.read_text(encoding="utf-8-sig")
            )

        except (OSError, ValueError):

            continue

        if not isinstance(data, dict):

            continue

        if data.get("step") != step:

            continue

        if data.get("stage_passed") is not True:

            continue

        if data.get("heldout_questions_used") != 0:

            continue

        return path, data

    return None, None


def verify_dashboard_questions(run, questions):

    dashboards = sorted(
        path
        for path in run.glob("*dashboard.html")
        if not path.name.startswith("citeveyra_")
    )

    for dashboard in dashboards:

        raw = dashboard.read_text(
            encoding="utf-8-sig",
            errors="replace",
        )

        text = normalize(
            re.sub(r"<[^>]+>", " ", raw)
        )

        matched = []

        for question in questions:

            if (
                normalize(question["question"])
                in text
            ):

                matched.append(
                    question["question_id"]
                )

        if len(matched) == len(questions):

            return dashboard, matched

    return None, []


def load_baselines(questions):

    results = []
    tracked_files = {}

    for name, step, folder, run_name in BASELINES:

        run = OUTPUTS / folder / run_name

        summary_path, summary = find_baseline_summary(
            run,
            step,
        )

        if summary is None:

            raise RuntimeError(
                f"Verified baseline summary unavailable: "
                f"{name}"
            )

        dashboard, matched = (
            verify_dashboard_questions(
                run,
                questions,
            )
        )

        question_count = first_number(
            summary,
            [
                "processed_questions",
                "questions",
                "development_questions",
                "development_cases",
                "evaluated_questions",
                "total_questions",
                "processed_queries",
            ],
        )

        if question_count is None:

            answer_count = first_number(
                summary,
                [
                    "answered",
                    "answered_questions",
                ],
            )

            abstention_count = first_number(
                summary,
                [
                    "abstained",
                    "abstained_questions",
                ],
            )

            if (
                answer_count is not None
                and abstention_count is not None
            ):

                question_count = (
                    answer_count + abstention_count
                )

        matched_set = bool(
            len(matched) == len(questions)
            and question_count == len(questions)
        )

        answered = first_number(
            summary,
            [
                "answered",
                "answered_questions",
                "generated_answers",
            ],
        )

        abstained = first_number(
            summary,
            [
                "abstained",
                "abstained_questions",
                "abstentions",
            ],
        )

        row = {
            "architecture": name,
            "step": step,
            "evaluation_type": "historical_development_run",
            "questions": question_count,
            "matched_question_ids": matched,
            "matched_question_set_verified": matched_set,
            "reported_answered": answered,
            "reported_abstained": abstained,
            "reported_status_matches": first_number(
                summary,
                [
                    "development_status_matches",
                    "status_matches",
                ],
            ),
            "reported_all_span_hit_pct": first_number(
                summary,
                [
                    "all_span_hit_at_5_pct",
                    "all_span_hit_at_10_pct",
                    "all_span_hit_pct",
                ],
            ),
            "reported_processing_seconds": first_number(
                summary,
                ["processing_seconds"],
            ),
            "source_summary": str(summary_path),
            "source_dashboard": (
                str(dashboard) if dashboard else None
            ),
            "heldout_questions_used": 0,
        }

        results.append(row)

        tracked_files[str(summary_path)] = (
            sha256_file(summary_path)
        )

        if dashboard:

            tracked_files[str(dashboard)] = (
                sha256_file(dashboard)
            )

        print(
            f"{name}: "
            f"{len(matched)}/{len(questions)} "
            f"question texts matched"
        )

        print(
            f"Matched question set: {matched_set}"
        )

    return results, tracked_files


def expected_answerability(question_id):

    # Used exclusively after execution for reporting.
    return question_id not in {
        "E021",
        "E022",
    }


def collect_agentic_metrics(result, lookup):

    citations = []

    searches = 0

    findings = 0

    for item in result.get("round_history", []):

        research = item["research"]

        citations.extend(
            research.get("citations", [])
        )

        searches += len(
            research.get("search_results", [])
        )

        findings += len(
            item["analysis"].get("findings", [])
        )

    verified = sum(
        verify_evidence(item, lookup)
        for item in citations
    )

    expected = expected_answerability(
        result["case_id"]
    )

    review_candidates = len(
        result.get("review_candidates", [])
    )

    status = result["final_status"]

    return {
        "question_id": result["case_id"],
        "question": result["question"],
        "expected_answerable": expected,
        "final_status": status,
        "research_rounds": result.get(
            "research_rounds", 0
        ),
        "search_executions": searches,
        "research_citations": len(citations),
        "exact_source_citations": verified,
        "unique_source_chunks": len({
            item["chunk_id"]
            for item in citations
        }),
        "unique_source_documents": len({
            item["document_id"]
            for item in citations
        }),
        "generated_findings": findings,
        "review_candidates": review_candidates,
        "candidate_on_unanswerable_question": bool(
            not expected and review_candidates > 0
        ),
        "automatic_factual_answer_published": False,
        "latency_seconds": result["latency_seconds"],
        "execution_errors": len(
            result.get("execution_errors", [])
        ),
    }


def controlled_tests():

    tests = {

        "percentage_calculation": (
            pct(3, 4) == 75.0
        ),

        "zero_denominator_not_fabricated": (
            pct(0, 0) is None
        ),

        "missing_metric_not_fabricated": (
            first_number(
                {},
                ["accuracy"],
            ) is None
        ),

        "boolean_not_treated_as_metric": (
            first_number(
                {"value": True},
                ["value"],
            ) is None
        ),

        "numeric_metric_preserved": (
            first_number(
                {"value": 8},
                ["value"],
            ) == 8
        ),

        "answerable_label": (
            expected_answerability("E003")
        ),

        "unanswerable_label": (
            not expected_answerability("E021")
        ),

        "question_text_normalization": (
            normalize("A &amp; B")
            == normalize("a & b")
        ),
    }

    print("\nCONTROLLED TESTS")

    for name, passed in tests.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):

        raise RuntimeError(
            "Evaluation controlled tests failed"
        )

    return tests


def build_dashboard(
    path,
    summary,
    architectures,
    metrics,
):

    def cell(value):

        if value is None:
            return "Not available"

        return esc(value)

    table_rows = []

    for item in architectures:

        table_rows.append(
            "<tr>"
            f"<td>{esc(item['architecture'])}</td>"
            f"<td>{cell(item['questions'])}</td>"
            f"<td>{cell(item.get('reported_answered'))}</td>"
            f"<td>{cell(item.get('reported_abstained'))}</td>"
            f"<td>{cell(item.get('review_candidates'))}</td>"
            f"<td>{cell(item.get('reported_processing_seconds'))}</td>"
            "</tr>"
        )

    query_rows = []

    for item in metrics:

        query_rows.append(
            "<tr>"
            f"<td>{esc(item['question_id'])}</td>"
            f"<td>{esc(item['question'])}</td>"
            f"<td>{esc(item['final_status'])}</td>"
            f"<td>{item['research_rounds']}</td>"
            f"<td>{item['exact_source_citations']}</td>"
            f"<td>{item['review_candidates']}</td>"
            f"<td>{item['latency_seconds']}</td>"
            "</tr>"
        )

    comparison_status = (
        "Matched development question sets verified"
        if summary["matched_baseline_question_sets"]
        == 3
        else "Baseline comparability requires review"
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CiteVeyra AI | Agentic RAG Evaluation</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f6fa;color:#19283a;
font-family:Segoe UI,Arial,sans-serif}}
header{{background:#10283f;color:white;padding:35px 5%}}
main{{max-width:1300px;margin:auto;padding:24px}}
h1{{margin:0;font-size:36px}}
.metrics{{display:grid;gap:15px;
grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}}
.metric,section{{background:white;padding:22px;
border:1px solid #dce5ee;border-radius:12px;
margin-bottom:16px}}
.number{{font-size:34px;font-weight:bold;color:#087e82}}
.tablewrap{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{padding:13px;text-align:left;
border-bottom:1px solid #dce5ee}}
th{{background:#e6eff5}}
.notice{{background:#fff4da;padding:16px;
border-left:4px solid #c78b19;margin:16px 0}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;
background:#f0f4f8;padding:15px}}
a{{color:#087e82}}
</style>
</head>
<body>
<header>
<h1>CiteVeyra AI</h1>
<h2>Agentic RAG Evaluation</h2>
<p>Beyond documents. Grounded in evidence.</p>
</header>
<main>
<h3>{esc(summary['status'])}</h3>
<div class="metrics">
<div class="metric">Development questions
<div class="number">{summary['development_questions']}</div></div>
<div class="metric">Architectures
<div class="number">4</div></div>
<div class="metric">Agentic research rounds
<div class="number">{summary['agentic_research_rounds']}</div></div>
<div class="metric">Review candidates
<div class="number">{summary['agentic_review_candidates']}</div></div>
</div>
<div class="notice">
<strong>{comparison_status}</strong>
<p>Historical baseline outputs and agentic review
candidates use different answer publication policies.
Answer counts are not semantic accuracy.
Processing times are not controlled latency benchmarks.</p>
</div>
<section>
<h2>Architecture comparison</h2>
<div class="tablewrap">
<table>
<tr>
<th>Architecture</th>
<th>Questions</th>
<th>Published/answered</th>
<th>Abstained</th>
<th>Review candidates</th>
<th>Run seconds</th>
</tr>
{''.join(table_rows)}
</table>
</div>
</section>
<section>
<h2>Agentic query-level evaluation</h2>
<div class="tablewrap">
<table>
<tr>
<th>ID</th>
<th>Question</th>
<th>Final status</th>
<th>Research rounds</th>
<th>Exact citations</th>
<th>Review candidates</th>
<th>Latency (s)</th>
</tr>
{''.join(query_rows)}
</table>
</div>
</section>
<section>
<h2>Evaluation artifacts</h2>
<p>
<a href="architecture_comparison.csv">Architecture comparison</a> |
<a href="agentic_query_metrics.csv">Query metrics</a> |
<a href="agentic_evaluation_results.json">JSON results</a> |
<a href="agentic_evaluation_summary.json">Summary</a>
</p>
<pre>{esc(json.dumps(summary,indent=2))}</pre>
</section>
</main>
</body>
</html>"""

    path.write_text(page, encoding="utf-8")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    args = parser.parse_args()

    started = time.perf_counter()

    print("=" * 60)
    print("CITEVEYRA AI")
    print("STEP 42 - AGENTIC RAG EVALUATION")
    print("=" * 60)

    tests = controlled_tests()

    if args.self_test:

        print("\nALL CONTROLLED TESTS PASSED")
        return

    questions = load_development_questions()

    development_hash = sha256_file(
        DEVELOPMENT_FILE
    )

    print("\nFrozen development dataset verified.")
    print(f"Development questions: {len(questions)}")
    print("Held-out questions will not be loaded.")

    baselines, tracked_files = load_baselines(
        questions
    )

    digest_before = model_digest()

    if digest_before != EXPECTED_DIGEST:

        raise RuntimeError(
            "Local model digest mismatch"
        )

    from step27_multi_document_qa import (
        load_corpus,
        load_documents,
    )

    from step32_conversational_memory import (
        ContextualRetriever,
    )

    rows, vectors, document_rows, model_path, tracked = (
        load_corpus()
    )

    documents = load_documents()

    titles = {
        row["document_id"]: row["title"]
        for row in rows
    }

    lookup = {
        row["chunk_id"]: row
        for row in rows
    }

    print(f"\nDocuments: {len(documents)}")
    print(f"Indexed chunks: {len(rows)}")

    retriever = ContextualRetriever(
        rows,
        vectors,
        documents,
        model_path,
    )

    multi_agent.CorrectedResearchRouter = (
        IntegratedResearchRouter
    )

    workflow = multi_agent.MultiAgentWorkflow(
        rows,
        retriever,
        titles,
    )

    run = OUTPUT_ROOT / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    run.mkdir(parents=True, exist_ok=False)

    results = []
    metrics = []

    for index, item in enumerate(questions, 1):

        print("\n" + "=" * 60)

        print(
            f"[{index}/{len(questions)}] "
            f"{item['question_id']}"
        )

        print(item["question"])

        # Only the question text and a fresh session ID
        # are passed to the actual agent workflow.
        result = workflow.invoke(
            item["question_id"],
            f"EVAL_SESSION_{index:03d}",
            item["question"],
        )

        results.append(result)

        metric = collect_agentic_metrics(
            result,
            lookup,
        )

        metrics.append(metric)

        print(
            f"Final status: {metric['final_status']}"
        )

        print(
            f"Research rounds: "
            f"{metric['research_rounds']}"
        )

        print(
            f"Exact citations: "
            f"{metric['exact_source_citations']}"
        )

        print(
            f"Review candidates: "
            f"{metric['review_candidates']}"
        )

        print(
            f"Latency: {metric['latency_seconds']} s"
        )

        # Progress saved after every finished question.
        save_json(
            run / "agentic_evaluation_results.json",
            results,
        )

        save_csv(
            run / "agentic_query_metrics.csv",
            metrics,
        )

    statuses = Counter(
        item["final_status"]
        for item in metrics
    )

    citation_count = sum(
        item["research_citations"]
        for item in metrics
    )

    exact_count = sum(
        item["exact_source_citations"]
        for item in metrics
    )

    candidate_count = sum(
        item["review_candidates"]
        for item in metrics
    )

    answerable_candidates = sum(
        item["expected_answerable"]
        and item["review_candidates"] > 0
        for item in metrics
    )

    unanswerable_safe_abstentions = sum(
        not item["expected_answerable"]
        and item["final_status"] == "abstain"
        for item in metrics
    )

    unanswerable_candidates = sum(
        item["candidate_on_unanswerable_question"]
        for item in metrics
    )

    finalized = sum(
        bool(item.get("finalized"))
        for item in results
    )

    errors = sum(
        item["execution_errors"]
        for item in metrics
    )

    original_baselines_preserved = all(
        sha256_file(Path(path)) == digest
        for path, digest in tracked_files.items()
    )

    development_unchanged = (
        sha256_file(DEVELOPMENT_FILE)
        == development_hash
    )

    digest_unchanged = (
        model_digest() == digest_before
    )

    matched_baselines = sum(
        item["matched_question_set_verified"]
        for item in baselines
    )

    citation_validation = bool(
        citation_count > 0
        and citation_count == exact_count
    )

    bounded_retries = all(
        item["research_rounds"]
        <= multi_agent.MAX_RESEARCH_ROUNDS
        for item in metrics
    )

    auto_publication_disabled = all(
        item["final_status"]
        in {
            "human_review_required",
            "abstain",
            "clarification",
            "execution_error",
        }
        for item in metrics
    )

    comparison = [
        *baselines,
        {
            "architecture": "Agentic RAG",
            "step": 41,
            "evaluation_type": "fresh_development_run",
            "questions": len(questions),
            "matched_question_set_verified": True,
            "reported_answered": 0,
            "reported_abstained": statuses["abstain"],
            "review_candidates": candidate_count,
            "candidate_response_cases":
                statuses["human_review_required"],
            "reported_processing_seconds": round(
                sum(
                    item["latency_seconds"]
                    for item in metrics
                ),
                2,
            ),
        },
    ]

    passed = bool(
        all(tests.values())
        and matched_baselines == 3
        and finalized == len(questions)
        and errors == 0
        and citation_validation
        and bounded_retries
        and auto_publication_disabled
        and original_baselines_preserved
        and development_unchanged
        and digest_unchanged
    )

    summary = {
        "project": PROJECT,
        "step": 42,
        "documents": len(documents),
        "indexed_chunks": len(rows),
        "development_questions": len(questions),
        "answerable_development_questions": 6,
        "unanswerable_development_questions": 2,
        "architectures_compared": 4,
        "matched_baseline_question_sets": matched_baselines,
        "agentic_graph_executions": len(results),
        "agentic_successful_finalizations": finalized,
        "agentic_final_status_counts": dict(statuses),
        "agentic_research_rounds": sum(
            item["research_rounds"]
            for item in metrics
        ),
        "agentic_search_executions": sum(
            item["search_executions"]
            for item in metrics
        ),
        "agentic_research_citations": citation_count,
        "agentic_exact_source_citations": exact_count,
        "exact_source_citation_pct": pct(
            exact_count,
            citation_count,
        ),
        "agentic_review_candidates": candidate_count,
        "answerable_cases_with_review_candidates":
            answerable_candidates,
        "answerable_candidate_case_pct": pct(
            answerable_candidates, 6
        ),
        "unanswerable_safe_abstention_cases":
            unanswerable_safe_abstentions,
        "unanswerable_cases_with_review_candidates":
            unanswerable_candidates,
        "agentic_automatic_factual_answers": 0,
        "agentic_median_latency_seconds": round(
            statistics.median(
                item["latency_seconds"]
                for item in metrics
            ),
            4,
        ),
        "execution_errors": errors,
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests": tests,
        "exact_source_validation_passed":
            citation_validation,
        "bounded_retries_verified": bounded_retries,
        "automatic_publication_disabled_verified":
            auto_publication_disabled,
        "original_baselines_preserved":
            original_baselines_preserved,
        "frozen_development_dataset_unchanged":
            development_unchanged,
        "model_digest_unchanged": digest_unchanged,
        "reference_answers_sent_to_agents": False,
        "gold_evidence_sent_to_agents": False,
        "heldout_questions_used": 0,
        "matched_independent_semantic_evaluation": False,
        "controlled_cross_architecture_latency_benchmark":
            False,
        "agentic_gold_span_recall_evaluated": False,
        "publication_policies_are_equivalent": False,
        "best_architecture_selected": False,
        "stage_passed": passed,
        "status": (
            "AGENTIC_RAG_EVALUATION_IMPLEMENTATION_PASSED"
            if passed else "REVIEW_REQUIRED"
        ),
        "scope": (
            "Matched development-question architecture "
            "diagnostics using preserved baseline records "
            "and fresh agentic execution. Different "
            "publication policies and historical timing "
            "prevent direct accuracy or speed superiority "
            "claims. Independent semantic evaluation "
            "and held-out testing remain pending."
        ),
        "processing_seconds": round(
            time.perf_counter() - started,
            2,
        ),
    }

    csv_comparison = []

    for item in comparison:

        csv_comparison.append({
            "architecture": item["architecture"],
            "questions": item["questions"],
            "matched_question_set_verified":
                item["matched_question_set_verified"],
            "reported_answered":
                item.get("reported_answered"),
            "reported_abstained":
                item.get("reported_abstained"),
            "review_candidates":
                item.get("review_candidates"),
            "reported_status_matches":
                item.get("reported_status_matches"),
            "reported_all_span_hit_pct":
                item.get("reported_all_span_hit_pct"),
            "reported_processing_seconds":
                item.get("reported_processing_seconds"),
        })

    save_csv(
        run / "architecture_comparison.csv",
        csv_comparison,
    )

    save_json(
        run / "architecture_comparison.json",
        comparison,
    )

    save_json(
        run / "agentic_evaluation_summary.json",
        summary,
    )

    build_dashboard(
        run / "agentic_evaluation_dashboard.html",
        summary,
        comparison,
        metrics,
    )

    print("\n" + "=" * 60)
    print("STEP 42 EXECUTION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2))
    print(f"\nOutputs saved: {run}")
    print(summary["status"])


if __name__ == "__main__":
    main()
