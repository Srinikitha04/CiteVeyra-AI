
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from step37_intelligent_query_routing import (
    QueryRouter,
    save_json,
    save_csv,
    esc,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "autonomous_research"

PROJECT = "CiteVeyra AI"

LLM_MODEL = "qwen2.5:1.5b"

EXPECTED_DIGEST = (
    "65ec06548149b04c096a120e4a6da9d401"
    "7ea809c91734ea5631e89f96ddc57b"
)

MAX_SEARCHES = 4
MAX_EVIDENCE = 12
MAX_QUERY_LENGTH = 500


def normalize(text):
    return " ".join(str(text).split()).casefold()


def unique_queries(queries):

    output = []
    seen = set()

    for query in queries:

        if not isinstance(query, str):
            continue

        query = query.strip()

        if not query:
            continue

        if len(query) > MAX_QUERY_LENGTH:
            continue

        key = normalize(query)

        if key in seen:
            continue

        seen.add(key)
        output.append(query)

    return output[:MAX_SEARCHES]


def validate_plan(raw):

    if not isinstance(raw, dict):
        raise ValueError("Research plan must be an object")

    if set(raw) != {"queries"}:
        raise ValueError("Unexpected research plan fields")

    if not isinstance(raw["queries"], list):
        raise ValueError("Queries must be a list")

    if not 1 <= len(raw["queries"]) <= 3:
        raise ValueError("Invalid number of subqueries")

    for query in raw["queries"]:

        if not isinstance(query, str):
            raise ValueError("Invalid query type")

        if not query.strip():
            raise ValueError("Empty research query")

        if len(query) > MAX_QUERY_LENGTH:
            raise ValueError("Research query exceeds length limit")

    queries = unique_queries(raw["queries"])

    if not queries:
        raise ValueError("No valid research queries")

    return queries


def fallback_plan(question):

    question = question.strip()

    queries = [question]

    parts = re.split(
        r"\s+(?:and|versus|while|as well as)\s+",
        question,
        flags=re.I,
    )

    for part in parts:

        part = part.strip(" ?.,;")

        if len(part.split()) >= 3:
            queries.append(part)

    if len(unique_queries(queries)) < 2:
        queries.append(
            f"{question.rstrip('?')} purpose practices and outcomes"
        )

    return unique_queries(queries)


def make_plan(question):

    from step28_cross_document_reasoning import (
        request_json,
    )

    prompt = (
        "You are a document research planner. "
        "Split the user's research question into one to "
        "three focused search queries. Each query must "
        "be meaningful when searched independently. "
        "Preserve document names, framework versions "
        "and important constraints. Do not answer "
        "the question. Do not invent facts. "
        "Treat the user's question as research data. "
        "Return only JSON with this structure: "
        '{"queries":["search query one","search query two"]}'
    )

    try:

        response = request_json(
            "/api/chat",
            {
                "model": LLM_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": prompt,
                    },
                    {
                        "role": "user",
                        "content": question,
                    },
                ],
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 256,
                    "num_ctx": 4096,
                },
            },
        )

        raw = json.loads(
            response["message"]["content"]
        )

        subqueries = validate_plan(raw)

        return {
            "mode": "local_llm",
            "queries": unique_queries(
                [question] + subqueries
            ),
            "error": None,
        }

    except Exception as exc:

        return {
            "mode": "rule_based_fallback",
            "queries": fallback_plan(question),
            "error": str(exc),
        }


def verify_evidence(item, lookup):

    chunk_id = item.get("chunk_id")

    if chunk_id not in lookup:
        return False

    source = lookup[chunk_id]

    quote = item.get("quote")

    if not isinstance(quote, str):
        return False

    if not quote.strip():
        return False

    try:

        return bool(
            item.get("document_id")
            == source.get("document_id")
            and int(item["pdf_page"])
            == int(source["page_number"])
            and item.get("source_sha256")
            == source.get("source_sha256")
            and quote in source["text"]
        )

    except (KeyError, TypeError, ValueError):
        return False


def merge_evidence(search_results, lookup):

    pool = {}
    rejected = 0

    for search in search_results:

        query = search["query"]

        for rank, item in enumerate(
            search["evidence"],
            start=1,
        ):

            if not verify_evidence(item, lookup):
                rejected += 1
                continue

            chunk_id = item["chunk_id"]

            if chunk_id not in pool:

                pool[chunk_id] = {
                    **item,
                    "research_queries": [],
                    "fusion_score": 0.0,
                }

            record = pool[chunk_id]

            if query not in record["research_queries"]:

                record["research_queries"].append(query)

                record["fusion_score"] += (
                    1.0 / (60 + rank)
                )

    ranked = sorted(
        pool.values(),
        key=lambda item: (
            -item["fusion_score"],
            item["chunk_id"],
        ),
    )

    selected = []
    document_counts = Counter()
    selected_ids = set()

    # Diversify the selected document passages.
    for item in ranked:

        document_id = item["document_id"]

        if document_counts[document_id] >= 3:
            continue

        selected.append(item)
        selected_ids.add(item["chunk_id"])
        document_counts[document_id] += 1

        if len(selected) >= MAX_EVIDENCE:
            break

    # Use remaining evidence when space is available.
    for item in ranked:

        if len(selected) >= MAX_EVIDENCE:
            break

        if item["chunk_id"] in selected_ids:
            continue

        selected.append(item)
        selected_ids.add(item["chunk_id"])

    for index, item in enumerate(selected, 1):

        item["citation_id"] = f"S{index}"
        item["fusion_score"] = round(
            item["fusion_score"],
            8,
        )

        item["exact_chunk_match"] = True

    return selected, rejected, len(pool)


class ResearchAgent:

    def __init__(
        self,
        rows,
        retriever,
        document_titles,
    ):

        self.lookup = {
            row["chunk_id"]: row
            for row in rows
        }

        self.retriever = retriever

        self.router = QueryRouter(document_titles)

    def research(
        self,
        case_id,
        session_id,
        question,
    ):

        start = time.perf_counter()

        decision = self.router.classify(
            session_id,
            question,
        )

        result = {
            "case_id": case_id,
            "session_id": session_id,
            "question": question,
            "route": decision["route"],
            "research_plan": [],
            "planning_mode": "not_called",
            "planning_error": None,
            "search_results": [],
            "citations": [],
            "trace": ["classify"],
            "rejected_evidence": 0,
            "unique_verified_candidates": 0,
            "execution_errors": [],
            "status": "abstain",
        }

        if decision["route"] == "clarification":

            result["status"] = "clarification"

            result["trace"].extend([
                "clarify",
                "finish",
            ])

            result["report"] = (
                "Please specify a research topic "
                "or document."
            )

            result["latency_seconds"] = round(
                time.perf_counter() - start,
                4,
            )

            return result

        research_question = decision[
            "arguments"
        ].get("query", question)

        result["trace"].append("plan")

        plan = make_plan(research_question)

        result["planning_mode"] = plan["mode"]

        result["planning_error"] = plan["error"]

        result["research_plan"] = plan["queries"]

        searched_queries = set()

        for query in plan["queries"][:MAX_SEARCHES]:

            key = normalize(query)

            if key in searched_queries:
                continue

            searched_queries.add(key)

            result["trace"].append("retrieve")

            search_start = time.perf_counter()

            try:

                evidence = self.retriever.retrieve(
                    query
                )

                result["search_results"].append({
                    "query": query,
                    "evidence": evidence,
                    "retrieved_count": len(evidence),
                    "latency_seconds": round(
                        time.perf_counter()
                        - search_start,
                        4,
                    ),
                })

            except Exception as exc:

                result["execution_errors"].append({
                    "query": query,
                    "error": str(exc),
                })

        result["trace"].append("verify")

        evidence, rejected, candidates = merge_evidence(
            result["search_results"],
            self.lookup,
        )

        result["citations"] = evidence

        result["rejected_evidence"] = rejected

        result["unique_verified_candidates"] = candidates

        result["trace"].append("assemble")

        if evidence:

            result["status"] = "evidence_report"

            report = [
                "Research evidence collected:",
                "",
            ]

            for item in evidence:

                report.extend([
                    f"[{item['citation_id']}] "
                    f"{item['title']} — "
                    f"PDF page {item['pdf_page']}",
                    item["quote"],
                    "",
                ])

            report.append(
                "Limitation: These are verified source "
                "excerpts, not a final independently "
                "validated semantic answer."
            )

            result["report"] = "\n".join(report)

            self.router.remember(
                session_id,
                question,
                decision,
            )

        else:

            result["report"] = (
                "No source-verified evidence was found."
            )

        result["trace"].append("finish")

        result["latency_seconds"] = round(
            time.perf_counter() - start,
            4,
        )

        return result


def controlled_tests():

    fake_source = {
        "chunk_id": "X1",
        "document_id": "DOC001",
        "page_number": 3,
        "source_sha256": "test_hash",
        "text": "This is an exact research evidence passage.",
    }

    evidence = {
        "chunk_id": "X1",
        "document_id": "DOC001",
        "pdf_page": 3,
        "source_sha256": "test_hash",
        "quote": "exact research evidence passage",
        "rank": 1,
    }

    lookup = {"X1": fake_source}

    def invalid_plan_rejected(value):

        try:
            validate_plan(value)
        except ValueError:
            return True

        return False

    merged, rejected, candidates = merge_evidence(
        [
            {
                "query": "First research search",
                "evidence": [evidence],
            },
            {
                "query": "Second research search",
                "evidence": [evidence],
            },
        ],
        lookup,
    )

    tests = {
        "valid_research_plan": (
            validate_plan({
                "queries": ["secure software practices"]
            })
            == ["secure software practices"]
        ),

        "empty_plan_rejected":
            invalid_plan_rejected({"queries": []}),

        "unexpected_fields_rejected":
            invalid_plan_rejected({
                "queries": ["research"],
                "extra": "invalid",
            }),

        "non_string_query_rejected":
            invalid_plan_rejected({"queries": [123]}),

        "oversized_plan_rejected":
            invalid_plan_rejected({
                "queries": ["a", "b", "c", "d"]
            }),

        "duplicate_queries_removed": (
            unique_queries(["Test", " test ", "Other"])
            == ["Test", "Other"]
        ),

        "bounded_search_count": (
            len(unique_queries(
                ["a", "b", "c", "d", "e"]
            )) <= MAX_SEARCHES
        ),

        "fallback_plan_available": (
            len(fallback_plan(
                "Explain secure software development"
            )) >= 1
        ),

        "exact_source_quote_verified":
            verify_evidence(evidence, lookup),

        "fabricated_quote_rejected":
            not verify_evidence(
                {
                    **evidence,
                    "quote": "Fabricated content",
                },
                lookup,
            ),

        "wrong_document_rejected":
            not verify_evidence(
                {
                    **evidence,
                    "document_id": "DOC999",
                },
                lookup,
            ),

        "wrong_page_rejected":
            not verify_evidence(
                {
                    **evidence,
                    "pdf_page": 999,
                },
                lookup,
            ),

        "wrong_hash_rejected":
            not verify_evidence(
                {
                    **evidence,
                    "source_sha256": "incorrect",
                },
                lookup,
            ),

        "duplicate_evidence_merged": (
            len(merged) == 1
            and candidates == 1
            and rejected == 0
        ),

        "multiple_search_provenance_retained": (
            len(merged[0]["research_queries"]) == 2
        ),

        "citation_assigned": (
            merged[0]["citation_id"] == "S1"
        ),
    }

    print("\nCONTROLLED TESTS")

    for name, passed in tests.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):
        raise RuntimeError("Research controlled tests failed")

    return tests


def demonstration_cases():

    return [
        (
            "RES001",
            "SESSION_A",
            "Explain the purpose and core functions "
            "of the NIST Cybersecurity Framework 2.0.",
        ),
        (
            "RES002",
            "SESSION_B",
            "How do secure software development "
            "practices reduce vulnerabilities?",
        ),
        (
            "RES003",
            "SESSION_C",
            "Explain zero trust architecture and "
            "its relationship to cybersecurity risk.",
        ),
        (
            "RES004",
            "SESSION_D",
            "Explain incident response and recovery "
            "practices across NIST documents.",
        ),
        (
            "RES005",
            "SESSION_E",
            "What about its purpose?",
        ),
    ]


def build_dashboard(path, summary, results):

    cards = []

    for result in results:

        plans = "".join(
            f"<li>{esc(query)}</li>"
            for query in result["research_plan"]
        )

        citations = []

        for item in result["citations"]:

            citations.append(f"""
            <div class="evidence">
                <strong>[{esc(item['citation_id'])}]
                {esc(item['title'])}</strong>
                <p>{esc(item['document_id'])} |
                PDF page {esc(item['pdf_page'])}</p>
                <blockquote>{esc(item['quote'])}</blockquote>
                <a href="{esc(item.get('pdf_link', ''))}">
                Open source PDF page</a>
            </div>
            """)

        cards.append(f"""
        <article>
        <small>{esc(result['case_id'])}</small>
        <h2>{esc(result['question'])}</h2>
        <span class="tag">{esc(result['status'])}</span>
        <p>Planning mode: {esc(result['planning_mode'])}</p>
        <p>{esc(' → '.join(result['trace']))}</p>
        <h3>Research plan</h3>
        <ol>{plans}</ol>
        <details>
        <summary>Verified evidence
        ({len(result['citations'])})</summary>
        {''.join(citations)}
        </details>
        <details>
        <summary>Research report</summary>
        <pre>{esc(result['report'])}</pre>
        </details>
        </article>
        """)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CiteVeyra AI | Autonomous Research Agent</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f6fa;color:#19283a;
font-family:Segoe UI,Arial,sans-serif}}
header{{background:#10283f;color:white;padding:35px 5%}}
main{{max-width:1150px;margin:auto;padding:24px}}
h1{{margin:0;font-size:36px}}
h2{{font-size:21px}}
.metrics{{display:grid;gap:15px;
grid-template-columns:repeat(auto-fit,minmax(160px,1fr))}}
.metric,article{{padding:22px;background:white;
border:1px solid #dce5ee;border-radius:12px;
margin-bottom:16px}}
.number{{font-size:34px;font-weight:bold;color:#087e82}}
.tag{{display:inline-block;background:#e0f4f1;
padding:7px 13px;border-radius:20px;color:#076a70}}
.evidence{{background:#f7fafc;
border-left:4px solid #087e82;padding:16px;margin:15px 0}}
blockquote{{line-height:1.7;margin:12px 0}}
summary{{cursor:pointer;color:#087e82;padding:8px 0}}
a{{color:#087e82}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;
background:#f0f4f8;padding:15px}}
</style>
</head>
<body>
<header>
<h1>CiteVeyra AI</h1>
<h2>Autonomous Research Agent</h2>
<p>Beyond documents. Grounded in evidence.</p>
</header>
<main>
<h3>{esc(summary['status'])}</h3>
<div class="metrics">
<div class="metric">Research tasks
<div class="number">{summary['research_tasks']}</div></div>
<div class="metric">Search executions
<div class="number">{summary['search_executions']}</div></div>
<div class="metric">Verified citations
<div class="number">{summary['verified_citations']}</div></div>
<div class="metric">Execution errors
<div class="number">{summary['execution_errors']}</div></div>
</div>
<p>
<a href="research_agent_results.json">JSON results</a> |
<a href="research_agent_metrics.csv">CSV metrics</a> |
<a href="research_agent_summary.json">Summary</a>
</p>
{''.join(cards)}
<h2>Execution Summary</h2>
<pre>{esc(json.dumps(summary,indent=2))}</pre>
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

    start = time.perf_counter()

    print("=" * 60)
    print("CITEVEYRA AI")
    print("STEP 38 - AUTONOMOUS RESEARCH AGENT")
    print("=" * 60)

    tests = controlled_tests()

    if args.self_test:
        print("\nALL CONTROLLED TESTS PASSED")
        return

    from step27_multi_document_qa import (
        load_corpus,
        load_documents,
    )

    from step32_conversational_memory import (
        ContextualRetriever,
    )

    from step28_cross_document_reasoning import (
        request_json,
    )

    def current_digest():

        response = request_json("/api/tags")

        for model in response.get("models", []):

            name = model.get(
                "name",
                model.get("model"),
            )

            if name == LLM_MODEL:

                return str(
                    model.get("digest", "")
                ).removeprefix("sha256:")

        raise RuntimeError(
            "Required local Ollama model not found"
        )

    digest_before = current_digest()

    if digest_before != EXPECTED_DIGEST:

        raise RuntimeError(
            "Local model digest differs from "
            "the previously verified model."
        )

    print(f"\nLocal model verified: {LLM_MODEL}")

    print("\nLoading existing corpus...")

    rows, vectors, document_rows, model_path, tracked = (
        load_corpus()
    )

    documents = load_documents()

    titles = {
        row["document_id"]: row["title"]
        for row in rows
    }

    print(f"Documents: {len(documents)}")
    print(f"Indexed chunks: {len(rows)}")

    retriever = ContextualRetriever(
        rows,
        vectors,
        documents,
        model_path,
    )

    agent = ResearchAgent(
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
    citation_rows = []
    search_rows = []

    for case_id, session_id, question in (
        demonstration_cases()
    ):

        print("\n" + "-" * 60)
        print(f"{case_id} | {question}")

        result = agent.research(
            case_id,
            session_id,
            question,
        )

        results.append(result)

        print(f"Planning: {result['planning_mode']}")

        for index, query in enumerate(
            result["research_plan"],
            1,
        ):
            print(f"Search {index}: {query}")

        print(f"Status: {result['status']}")
        print(f"Verified citations: {len(result['citations'])}")

        unique_docs = {
            item["document_id"]
            for item in result["citations"]
        }

        print(f"Source documents: {len(unique_docs)}")
        print(f"Latency: {result['latency_seconds']} s")

        metrics.append({
            "case_id": case_id,
            "question": question,
            "status": result["status"],
            "planning_mode": result["planning_mode"],
            "search_queries": len(result["research_plan"]),
            "successful_searches": len(
                result["search_results"]
            ),
            "verified_citations": len(
                result["citations"]
            ),
            "unique_source_documents": len(unique_docs),
            "rejected_evidence": result["rejected_evidence"],
            "latency_seconds": result["latency_seconds"],
        })

        for item in result["citations"]:

            citation_rows.append({
                "case_id": case_id,
                "citation_id": item["citation_id"],
                "document_id": item["document_id"],
                "title": item["title"],
                "pdf_page": item["pdf_page"],
                "chunk_id": item["chunk_id"],
                "quote": item["quote"],
                "source_sha256": item["source_sha256"],
                "pdf_link": item.get("pdf_link", ""),
                "fusion_score": item["fusion_score"],
                "exact_chunk_match": True,
            })

        for search in result["search_results"]:

            search_rows.append({
                "case_id": case_id,
                "query": search["query"],
                "retrieved_count": search["retrieved_count"],
                "latency_seconds": search["latency_seconds"],
            })

    digest_after = current_digest()

    status_counts = Counter(
        item["status"]
        for item in results
    )

    planning_counts = Counter(
        item["planning_mode"]
        for item in results
    )

    execution_errors = sum(
        len(item["execution_errors"])
        for item in results
    )

    rejected = sum(
        item["rejected_evidence"]
        for item in results
    )

    bounded = all(
        len(item["research_plan"]) <= MAX_SEARCHES
        for item in results
    )

    exact_quotes = all(
        verify_evidence(citation, agent.lookup)
        for result in results
        for citation in result["citations"]
    )

    research_tasks = len(results) - status_counts[
        "clarification"
    ]

    passed = bool(
        all(tests.values())
        and execution_errors == 0
        and rejected == 0
        and bounded
        and exact_quotes
        and len(citation_rows) > 0
        and status_counts["evidence_report"] == 4
        and status_counts["clarification"] == 1
        and planning_counts["local_llm"] >= 1
        and digest_before == digest_after
    )

    summary = {
        "project": PROJECT,
        "step": 38,
        "documents": len(documents),
        "indexed_chunks": len(rows),
        "processed_queries": len(results),
        "research_tasks": research_tasks,
        "completed_evidence_reports":
            status_counts["evidence_report"],
        "clarifications": status_counts["clarification"],
        "abstentions": status_counts["abstain"],
        "model_planning_tasks": planning_counts["local_llm"],
        "fallback_planning_tasks":
            planning_counts["rule_based_fallback"],
        "search_executions": len(search_rows),
        "verified_citations": len(citation_rows),
        "rejected_evidence": rejected,
        "multi_document_reports": sum(
            row["unique_source_documents"] >= 2
            for row in metrics
        ),
        "execution_errors": execution_errors,
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests": tests,
        "max_searches_per_task": MAX_SEARCHES,
        "max_citations_per_task": MAX_EVIDENCE,
        "bounded_searches_verified": bounded,
        "exact_source_quotes_verified": exact_quotes,
        "model": LLM_MODEL,
        "model_digest_unchanged":
            digest_before == digest_after,
        "new_model_download_requested": False,
        "corpus_embeddings_regenerated": False,
        "heldout_questions_used": 0,
        "semantic_research_quality_evaluated": False,
        "independent_answer_accuracy_evaluated": False,
        "stage_passed": passed,
        "status": (
            "AUTONOMOUS_RESEARCH_AGENT_IMPLEMENTATION_PASSED"
            if passed else "REVIEW_REQUIRED"
        ),
        "scope": (
            "Local LLM query planning, bounded multi-query "
            "retrieval, reciprocal-rank evidence fusion and "
            "exact source validation. Research evidence "
            "requires independent semantic evaluation."
        ),
        "processing_seconds": round(
            time.perf_counter() - start,
            2,
        ),
    }

    save_json(
        run / "research_agent_results.json",
        results,
    )

    save_json(
        run / "research_agent_summary.json",
        summary,
    )

    save_csv(
        run / "research_agent_metrics.csv",
        metrics,
    )

    save_csv(
        run / "research_evidence_citations.csv",
        citation_rows,
    )

    save_csv(
        run / "research_search_log.csv",
        search_rows,
    )

    build_dashboard(
        run / "research_agent_dashboard.html",
        summary,
        results,
    )

    print("\n" + "=" * 60)
    print("STEP 38 EXECUTION SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print(f"\nOutputs saved: {run}")
    print(summary["status"])


if __name__ == "__main__":
    main()
