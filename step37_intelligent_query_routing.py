
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
OUTPUT_ROOT = OUTPUTS / "intelligent_query_routing"

PROJECT = "CiteVeyra AI"

ROUTES = {
    "document_catalog",
    "document_summary",
    "source_page",
    "version_comparison",
    "document_search",
    "contextual_search",
    "clarification",
}


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def esc(value):
    return html.escape(str(value), quote=True)


def latest_verified_artifact(folder, summary_file, artifact):
    candidates = sorted(
        (OUTPUTS / folder).glob("run_*"),
        reverse=True,
    )

    for run in candidates:
        summary_path = run / summary_file
        artifact_path = run / artifact

        if not summary_path.is_file():
            continue

        if not artifact_path.is_file():
            continue

        try:
            summary = json.loads(
                summary_path.read_text(encoding="utf-8-sig")
            )
        except (OSError, ValueError):
            continue

        if summary.get("stage_passed") is True:
            return artifact_path

    raise RuntimeError(
        f"No verified artifact found: {folder}/{artifact}"
    )


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


class QueryRouter:

    def __init__(self, document_titles):
        self.titles = document_titles
        self.sessions = {}

    def resolve_document(self, question):
        text = question.lower()

        identifiers = set(
            re.findall(
                r"\bDOC\d{3}\b",
                question.upper(),
            )
        )

        if len(identifiers) == 1:
            document_id = next(iter(identifiers))

            if document_id in self.titles:
                return document_id

            return None

        if len(identifiers) > 1:
            return None

        matches = [
            document_id
            for document_id, title in self.titles.items()
            if title.lower() in text
        ]

        if len(matches) == 1:
            return matches[0]

        return None

    def decision(self, route, reason, **arguments):
        return {
            "route": route,
            "reason": reason,
            "arguments": arguments,
        }

    def classify(self, session_id, question):

        question = question.strip()
        text = question.lower()

        if not question:
            return self.decision(
                "clarification",
                "Empty question",
            )

        if len(question) > 1000:
            return self.decision(
                "clarification",
                "Question exceeds supported length",
            )

        if re.search(
            r"\b(delete|modify|overwrite|execute commands)\b",
            text,
        ):
            return self.decision(
                "clarification",
                "Only read-only document queries are supported",
            )

        document_id = self.resolve_document(question)

        mentioned_ids = re.findall(
            r"\bDOC\d{3}\b",
            question.upper(),
        )

        if any(
            item not in self.titles
            for item in mentioned_ids
        ):
            return self.decision(
                "clarification",
                "Unknown document identifier",
            )

        comparison = bool(
            re.search(
                r"\b(compare|comparison|difference|versus|vs)\b",
                text,
            )
        )

        if comparison and (
            ("2018" in text and "2024" in text)
            or (
                "doc003" in text
                and "doc004" in text
            )
        ):
            return self.decision(
                "version_comparison",
                "Supported CSF version comparison",
            )

        if re.search(
            r"\b(list|show|display)\b.*\b(all|available|indexed)\b"
            r".*\b(documents|pdfs|files)\b",
            text,
        ) or re.search(
            r"\bhow many\b.*\b(documents|pdfs)\b",
            text,
        ):
            return self.decision(
                "document_catalog",
                "Document inventory intent",
            )

        page_match = re.search(
            r"\bpage\s+(\d+)\b",
            text,
        )

        if page_match:
            if not document_id:
                return self.decision(
                    "clarification",
                    "PDF page requires a document identifier",
                )

            page = int(page_match.group(1))

            if page < 1:
                return self.decision(
                    "clarification",
                    "PDF page must be positive",
                )

            return self.decision(
                "source_page",
                "Explicit document and page",
                document_id=document_id,
                page_number=page,
            )

        if re.search(
            r"\b(summary|summarize|summarise|overview)\b",
            text,
        ):
            if document_id:
                return self.decision(
                    "document_summary",
                    "Document summarization intent",
                    document_id=document_id,
                )

            return self.decision(
                "clarification",
                "Specify the document to summarize",
            )

        normalized = re.sub(
            r"[?.!,]+$",
            "",
            text,
        ).strip()

        vague_queries = {
            "show it",
            "explain it",
            "tell me more",
            "what about it",
            "describe it",
            "show that",
            "what is it",
        }

        previous_topic = self.sessions.get(session_id)

        if normalized in vague_queries:
            if not previous_topic:
                return self.decision(
                    "clarification",
                    "No previous topic in this session",
                )

            return self.decision(
                "contextual_search",
                "Follow-up resolved using session topic",
                query=(
                    f"{previous_topic}. "
                    "Provide additional relevant details."
                ),
            )

        if re.search(
            r"\b(its|their|that document|this framework)\b",
            text,
        ):
            if not previous_topic:
                return self.decision(
                    "clarification",
                    "Unresolved conversational reference",
                )

            return self.decision(
                "contextual_search",
                "Contextual follow-up",
                query=f"{previous_topic}. {question}",
            )

        if len(question.split()) < 3:
            return self.decision(
                "clarification",
                "Insufficient query information",
            )

        return self.decision(
            "document_search",
            "General knowledge retrieval",
            query=question,
        )

    def remember(self, session_id, question, decision):
        route = decision["route"]
        args = decision["arguments"]

        if route == "document_summary":
            self.sessions[session_id] = self.titles[
                args["document_id"]
            ]

        elif route == "source_page":
            self.sessions[session_id] = self.titles[
                args["document_id"]
            ]

        elif route == "version_comparison":
            self.sessions[session_id] = (
                "NIST Cybersecurity Framework "
                "2018 and 2024"
            )

        elif route == "document_search":
            self.sessions[session_id] = question[:500]


def controlled_tests():

    router = QueryRouter({
        "DOC003": "Cybersecurity Framework Version 1.1",
        "DOC004": "Cybersecurity Framework Version 2.0",
        "DOC012": "Secure Software Development Framework",
    })

    def route(question, session="TEST"):
        return router.classify(
            session,
            question,
        )["route"]

    tests = {
        "catalog_routing":
            route("List all available documents.")
            == "document_catalog",

        "summary_routing":
            route("Show summary of DOC012.")
            == "document_summary",

        "page_routing":
            route("Open page 10 of DOC004.")
            == "source_page",

        "version_comparison_routing":
            route("Compare CSF 2018 and 2024.")
            == "version_comparison",

        "general_search_routing":
            route("Explain incident recovery.")
            == "document_search",

        "ambiguous_query_clarifies":
            route("Show it.")
            == "clarification",

        "unknown_document_rejected":
            route("Show summary of DOC999.")
            == "clarification",

        "missing_page_document_rejected":
            route("Open page 10.")
            == "clarification",

        "invalid_page_rejected":
            route("Open page 0 of DOC004.")
            == "clarification",

        "write_operation_rejected":
            route("Delete all available documents.")
            == "clarification",

        "empty_query_clarifies":
            route("")
            == "clarification",
    }

    decision = router.classify(
        "SESSION_A",
        "Show summary of DOC012.",
    )

    router.remember(
        "SESSION_A",
        "Show summary of DOC012.",
        decision,
    )

    tests["contextual_followup_routing"] = (
        route(
            "What about its practices?",
            "SESSION_A",
        ) == "contextual_search"
    )

    tests["session_isolation"] = (
        route(
            "What about its practices?",
            "SESSION_B",
        ) == "clarification"
    )

    print("\nCONTROLLED TESTS")

    for name, passed in tests.items():
        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):
        raise RuntimeError(
            "A query routing controlled test failed"
        )

    return tests


class RouteExecutor:

    def __init__(
        self,
        rows,
        vectors,
        documents,
        model_path,
    ):

        from step32_conversational_memory import (
            ContextualRetriever,
        )

        self.rows = rows
        self.documents = documents

        self.titles = {
            row["document_id"]: row["title"]
            for row in rows
        }

        self.retriever = ContextualRetriever(
            rows,
            vectors,
            documents,
            model_path,
        )

        self.summary_path = latest_verified_artifact(
            "document_summarization",
            "document_summarization_summary.json",
            "document_summaries.jsonl",
        )

        self.summaries = {
            item["document_id"]: item
            for item in read_jsonl(self.summary_path)
        }

        self.comparison_path = latest_verified_artifact(
            "document_version_comparison",
            "version_comparison_summary.json",
            "version_comparison_results.jsonl",
        )

        self.comparisons = read_jsonl(
            self.comparison_path
        )

    def execute(self, decision):

        route = decision["route"]
        args = decision["arguments"]

        if route not in ROUTES:
            raise ValueError("Unknown route")

        if route == "clarification":
            return {
                "status": "clarification",
                "message": (
                    "Please specify the document, "
                    "PDF page or topic."
                ),
            }

        if route == "document_catalog":
            return {
                "status": "success",
                "documents": [
                    {
                        "document_id": document_id,
                        "title": title,
                    }
                    for document_id, title
                    in sorted(self.titles.items())
                ],
            }

        if route == "document_summary":

            document_id = args["document_id"]

            if document_id not in self.summaries:
                return {
                    "status": "abstain",
                    "message": "Summary unavailable.",
                }

            return {
                "status": "success",
                "document_id": document_id,
                "summary": self.summaries[document_id],
                "provenance": str(self.summary_path),
            }

        if route == "source_page":

            document_id = args["document_id"]
            page = args["page_number"]

            if document_id not in self.titles:
                raise ValueError("Unknown document")

            if type(page) is not int or page < 1:
                raise ValueError("Invalid page")

            records = [
                row for row in self.rows
                if row["document_id"] == document_id
                and int(row["page_number"]) == page
            ]

            if not records:
                return {
                    "status": "abstain",
                    "message": (
                        "No indexed native-text passages "
                        "found for this PDF page."
                    ),
                }

            return {
                "status": "success",
                "document_id": document_id,
                "pdf_page": page,
                "available_chunks": len(records),
                "passages": [
                    {
                        "chunk_id": row["chunk_id"],
                        "text": row["text"],
                        "source_url": row.get("source_url"),
                        "source_sha256": row.get(
                            "source_sha256"
                        ),
                    }
                    for row in records[:10]
                ],
            }

        if route == "version_comparison":

            valid_pairs = [
                item
                for item in self.comparisons
                if item.get("source_verified") is True
            ]

            return {
                "status": (
                    "success"
                    if valid_pairs
                    else "abstain"
                ),
                "verified_alignment_pairs": len(valid_pairs),
                "comparisons": valid_pairs[:5],
                "provenance": str(
                    self.comparison_path
                ),
                "limitation": (
                    "Text alignment is not proof "
                    "of semantic policy changes."
                ),
            }

        if route in {
            "document_search",
            "contextual_search",
        }:

            query = args["query"]

            if not query.strip():
                raise ValueError("Empty retrieval query")

            evidence = self.retriever.retrieve(query)

            return {
                "status": (
                    "success"
                    if evidence
                    else "abstain"
                ),
                "query": query,
                "evidence": evidence,
                "limitation": (
                    "Retrieved evidence requires "
                    "semantic relevance verification."
                ),
            }

        raise ValueError("Unhandled route")


def demonstration_cases():
    return [
        (
            "R001", "SESSION_A",
            "List all available PDF documents.",
            "document_catalog",
        ),
        (
            "R002", "SESSION_B",
            "Get the summary of DOC012.",
            "document_summary",
        ),
        (
            "R003", "SESSION_C",
            "Open PDF page 10 of DOC004.",
            "source_page",
        ),
        (
            "R004", "SESSION_D",
            "Compare CSF 2018 and 2024.",
            "version_comparison",
        ),
        (
            "R005", "SESSION_E",
            "Explain security incident recovery.",
            "document_search",
        ),
        (
            "R006", "SESSION_B",
            "What about its practices?",
            "contextual_search",
        ),
        (
            "R007", "SESSION_F",
            "Show it.",
            "clarification",
        ),
        (
            "R008", "SESSION_G",
            "Open PDF page 999999 of DOC004.",
            "source_page",
        ),
        (
            "R009", "SESSION_H",
            "What about its purpose?",
            "clarification",
        ),
    ]


def dashboard(path, summary, results):

    sections = []

    for item in results:
        result_text = json.dumps(
            item["result"],
            indent=2,
            ensure_ascii=False,
        )

        sections.append(
            f"""
            <article>
              <small>{esc(item['case_id'])} |
                {esc(item['session_id'])}</small>
              <h2>{esc(item['question'])}</h2>
              <span class="tag">
                {esc(item['route'])}
              </span>
              <p>{esc(item['reason'])}</p>
              <p>Status:
                <strong>{esc(item['status'])}</strong>
              </p>
              <p>Route matched: {esc(item['route_matched'])}
                 | Latency: {esc(item['latency_seconds'])} s
              </p>
              <details>
                <summary>View execution result</summary>
                <pre>{esc(result_text)}</pre>
              </details>
            </article>
            """
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CiteVeyra AI | Intelligent Query Routing</title>
<style>
* {{box-sizing:border-box}}
body {{
    margin:0;
    background:#f5f7fb;
    color:#172539;
    font-family:Segoe UI,Arial,sans-serif;
}}
header {{
    background:#10283f;
    color:white;
    padding:35px max(5%,20px);
}}
main {{max-width:1150px;margin:auto;padding:25px}}
h1 {{margin:0;font-size:36px}}
h2 {{font-size:20px}}
.subtitle {{color:#b6d9db}}
.metrics {{
    display:grid;
    grid-template-columns:repeat(auto-fit,minmax(160px,1fr));
    gap:15px;
}}
.metric,article {{
    background:white;
    border:1px solid #dde5ed;
    border-radius:12px;
    padding:22px;
    margin-bottom:15px;
}}
.number {{font-size:35px;font-weight:700;color:#087e82}}
.tag {{
    display:inline-block;
    background:#e0f4f1;
    color:#076a70;
    padding:6px 12px;
    border-radius:20px;
    font-size:13px;
}}
.status {{font-weight:bold;color:#087e82}}
pre {{
    background:#eef2f7;
    padding:15px;
    white-space:pre-wrap;
    overflow-wrap:anywhere;
    max-height:500px;
    overflow:auto;
}}
summary {{cursor:pointer;color:#087e82}}
a {{color:#087e82}}
</style>
</head>
<body>
<header>
<h1>CiteVeyra AI</h1>
<h2>Intelligent Query Routing</h2>
<p class="subtitle">Beyond documents. Grounded in evidence.</p>
</header>
<main>
<p class="status">{esc(summary['status'])}</p>
<div class="metrics">
<div class="metric">Queries
<div class="number">{summary['processed_queries']}</div></div>
<div class="metric">Matched routes
<div class="number">{summary['matched_routes']}</div></div>
<div class="metric">Route match
<div class="number">{summary['route_match_pct']}%</div></div>
<div class="metric">Errors
<div class="number">{summary['execution_errors']}</div></div>
</div>
<p>
<a href="query_routing_results.json">JSON results</a> |
<a href="query_routing_metrics.csv">CSV metrics</a> |
<a href="query_routing_summary.json">Summary</a>
</p>
{''.join(sections)}
<h2>Execution Summary</h2>
<pre>{esc(json.dumps(summary, indent=2))}</pre>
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
    print("STEP 37 - INTELLIGENT QUERY ROUTING")
    print("=" * 60)

    tests = controlled_tests()

    if args.self_test:
        print("\nALL CONTROLLED TESTS PASSED")
        return

    from step27_multi_document_qa import (
        load_corpus,
        load_documents,
    )

    print("\nLoading existing corpus...")

    rows, vectors, document_rows, model_path, tracked = (
        load_corpus()
    )

    documents = load_documents()

    print(f"Documents: {len(documents)}")
    print(f"Indexed chunks: {len(rows)}")

    executor = RouteExecutor(
        rows,
        vectors,
        documents,
        model_path,
    )

    router = QueryRouter(executor.titles)

    run = OUTPUT_ROOT / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    run.mkdir(parents=True, exist_ok=False)

    results = []
    metrics = []
    errors = []

    for case_id, session_id, question, expected in (
        demonstration_cases()
    ):

        case_start = time.perf_counter()

        decision = router.classify(
            session_id,
            question,
        )

        try:
            result = executor.execute(decision)
            status = result["status"]

            if status == "success":
                router.remember(
                    session_id,
                    question,
                    decision,
                )

        except Exception as exc:
            status = "execution_error"

            result = {
                "status": status,
                "message": str(exc),
            }

            errors.append({
                "case_id": case_id,
                "error": str(exc),
            })

        latency = round(
            time.perf_counter() - case_start,
            4,
        )

        matched = decision["route"] == expected

        record = {
            "case_id": case_id,
            "session_id": session_id,
            "question": question,
            "expected_route": expected,
            "route": decision["route"],
            "reason": decision["reason"],
            "arguments": decision["arguments"],
            "route_matched": matched,
            "status": status,
            "latency_seconds": latency,
            "result": result,
        }

        results.append(record)

        metrics.append({
            key: value
            for key, value in record.items()
            if key not in {"result", "arguments"}
        })

        print(
            f"\n{case_id} | {question}"
        )
        print(f"Route: {decision['route']}")
        print(f"Expected route: {expected}")
        print(f"Status: {status}")
        print(f"Matched: {matched}")
        print(f"Latency: {latency} seconds")

    matched_count = sum(
        item["route_matched"]
        for item in results
    )

    counts = Counter(
        item["route"]
        for item in results
    )

    statuses = Counter(
        item["status"]
        for item in results
    )

    expected_statuses = {
        "R001": "success",
        "R002": "success",
        "R003": "success",
        "R004": "success",
        "R005": "success",
        "R006": "success",
        "R007": "clarification",
        "R008": "abstain",
        "R009": "clarification",
    }

    correct_outcomes = sum(
        item["status"]
        == expected_statuses[item["case_id"]]
        for item in results
    )

    passed = bool(
        all(tests.values())
        and not errors
        and matched_count == len(results)
        and correct_outcomes == len(results)
    )

    summary = {
        "project": PROJECT,
        "step": 37,
        "documents": len(documents),
        "indexed_chunks": len(rows),
        "registered_routes": len(ROUTES),
        "processed_queries": len(results),
        "matched_routes": matched_count,
        "route_match_pct": round(
            matched_count / len(results) * 100,
            2,
        ),
        "expected_outcomes_matched": correct_outcomes,
        "route_counts": dict(counts),
        "execution_status_counts": dict(statuses),
        "execution_errors": len(errors),
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests": tests,
        "session_isolation_verified":
            tests["session_isolation"],
        "ambiguous_query_guard_enabled": True,
        "read_only_dispatch": True,
        "routing_method": (
            "Rule-based intent classification "
            "and session-aware dispatch"
        ),
        "new_model_download_requested": False,
        "corpus_embeddings_regenerated": False,
        "llm_generation_used_for_routing": False,
        "heldout_questions_used": 0,
        "independent_routing_accuracy_evaluated": False,
        "semantic_retrieval_accuracy_evaluated": False,
        "stage_passed": passed,
        "status": (
            "INTELLIGENT_QUERY_ROUTING_IMPLEMENTATION_PASSED"
            if passed
            else "REVIEW_REQUIRED"
        ),
        "scope": (
            "Controlled query routing and real read-only "
            "dispatch against existing indexed documents. "
            "Demonstration matches are not independent "
            "real-world accuracy."
        ),
        "processing_seconds": round(
            time.perf_counter() - start,
            2,
        ),
    }

    save_json(
        run / "query_routing_results.json",
        results,
    )

    save_json(
        run / "query_routing_summary.json",
        summary,
    )

    save_json(
        run / "execution_errors.json",
        errors,
    )

    save_csv(
        run / "query_routing_metrics.csv",
        metrics,
    )

    dashboard(
        run / "query_routing_dashboard.html",
        summary,
        results,
    )

    print("\n" + "=" * 60)
    print("STEP 37 EXECUTION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2))
    print(f"\nOutputs saved: {run}")
    print(summary["status"])


if __name__ == "__main__":
    main()
