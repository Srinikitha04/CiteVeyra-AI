import html
import importlib.metadata
import json
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path

from typing import TypedDict, Any

import numpy as np

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

import step27_multi_document_qa as previous

from step29_document_summarization import (
    save_json,
    save_csv,
)

from step31_contradiction_detection import (
    model_digest,
    EXPECTED_DIGEST,
)

from step32_conversational_memory import (
    ConversationMemory,
    ContextualRetriever,
)

from step33_structured_answer_generation import (
    prepare_sources,
    assemble_answer,
)

from step33a_structured_answer_correction import (
    corrected_generate_answer,
)

from step34_intelligent_abstention import (
    audit_record,
    required_document_from_topic,
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "langgraph_integration"

MAX_RETRIEVAL_ATTEMPTS = 2

TOP_K = 5


class AgentState(TypedDict, total=False):

    case_id: str

    session_id: str

    question: str

    remembered_topic: str

    rewritten_query: str

    memory_status: str

    required_document: Any

    sources: list

    previously_retrieved: list

    generation_result: dict

    audit: dict

    final_status: str

    final_answer: str

    retrieval_attempts: int

    trace: list


def require(condition, message):

    if not condition:

        raise ValueError(message)


def trace(state, node):

    return state.get("trace", []) + [node]


def route_memory(state):

    if state["memory_status"] == "clarification_required":

        return "finish"

    return "retrieve"


def route_retrieval(state):

    if not state["sources"]:

        return "finish"

    return "generate"


def route_verification(state):

    if (

        state["final_status"] == "abstain"

        and state["retrieval_attempts"]

        < MAX_RETRIEVAL_ATTEMPTS

    ):

        return "retrieve"

    return "finish"


def build_graph(

    memory_node,

    retrieve_node,

    generate_node,

    verify_node,

    finish_node

):

    graph = StateGraph(AgentState)

    graph.add_node(

        "memory",

        memory_node

    )

    graph.add_node(

        "retrieve",

        retrieve_node

    )

    graph.add_node(

        "generate",

        generate_node

    )

    graph.add_node(

        "verify",

        verify_node

    )

    graph.add_node(

        "finish",

        finish_node

    )

    graph.add_edge(

        START,

        "memory"

    )

    graph.add_conditional_edges(

        "memory",

        route_memory,

        {

            "retrieve": "retrieve",

            "finish": "finish",

        }

    )

    graph.add_conditional_edges(

        "retrieve",

        route_retrieval,

        {

            "generate": "generate",

            "finish": "finish",

        }

    )

    graph.add_edge(

        "generate",

        "verify"

    )

    graph.add_conditional_edges(

        "verify",

        route_verification,

        {

            "retrieve": "retrieve",

            "finish": "finish",

        }

    )

    graph.add_edge(

        "finish",

        END

    )

    return graph.compile()


def graph_tests():

    def fake_memory(state):

        clarify = (

            state["case_id"] == "clarify"

        )

        return {

            "memory_status": (

                "clarification_required"

                if clarify

                else "standalone"

            ),

            "final_status": (

                "clarification"

                if clarify

                else "pending"

            ),

            "trace": trace(state, "memory"),

        }

    def fake_retrieve(state):

        count = state.get(

            "retrieval_attempts",

            0

        ) + 1

        missing = state["case_id"] == "empty"

        return {

            "retrieval_attempts": count,

            "sources": (

                []

                if missing

                else [{"source_id": "S1"}]

            ),

            "final_status": (

                "abstain"

                if missing

                else "pending"

            ),

            "trace": trace(state, "retrieve"),

        }

    def fake_generate(state):

        return {

            "trace": trace(state, "generate"),

        }

    def fake_verify(state):

        rejected = (

            state["case_id"] == "always_abstain"

            or (

                state["case_id"] == "retry"

                and state["retrieval_attempts"] == 1

            )

        )

        return {

            "final_status": (

                "abstain"

                if rejected

                else "provisional_answer"

            ),

            "trace": trace(state, "verify"),

        }

    def fake_finish(state):

        return {

            "trace": trace(state, "finish"),

        }

    graph = build_graph(

        fake_memory,

        fake_retrieve,

        fake_generate,

        fake_verify,

        fake_finish

    )

    def run(case):

        return graph.invoke(

            {

                "case_id": case,

                "trace": [],

                "retrieval_attempts": 0,

            },

            config={

                "recursion_limit": 20

            }

        )

    direct = run("direct")

    assert direct["trace"] == [

        "memory",

        "retrieve",

        "generate",

        "verify",

        "finish",

    ]

    print("PASS - direct_success_path")

    retry = run("retry")

    assert (

        retry["retrieval_attempts"] == 2

        and retry["final_status"]

        == "provisional_answer"

    )

    print("PASS - conditional_retry")

    abstain = run("always_abstain")

    assert (

        abstain["retrieval_attempts"] == 2

        and abstain["final_status"] == "abstain"

    )

    print("PASS - bounded_retry_and_abstention")

    clarification = run("clarify")

    assert clarification["trace"] == [

        "memory",

        "finish"

    ]

    print("PASS - clarification_without_generation")

    empty = run("empty")

    assert empty["trace"] == [

        "memory",

        "retrieve",

        "finish"

    ]

    print("PASS - empty_evidence_without_generation")

    print("\nALL 5 LANGGRAPH CONTROLLED TESTS PASSED")


class AgentWorkflow:

    def __init__(

        self,

        rows,

        vectors,

        documents,

        model_path,

        database

    ):

        self.rows = rows

        self.vectors = vectors

        self.documents = documents

        self.memory = ConversationMemory(database)

        self.retriever = ContextualRetriever(

            rows,

            vectors,

            documents,

            model_path

        )

        print("Building existing-corpus BM25 index...")

        self.bm25 = previous.build_bm25(rows)

        self.lookup = {

            row["chunk_id"]: row

            for row in rows

        }

        self.document_titles = {

            row["document_id"]: row["title"]

            for row in rows

        }

        self.generation_logs = []

        self.graph = build_graph(

            self.memory_node,

            self.retrieve_node,

            self.generate_node,

            self.verify_node,

            self.finish_node

        )

    def memory_node(self, state):

        topic, rewritten, status = self.memory.plan(

            state["session_id"],

            state["question"]

        )

        required_document = (

            required_document_from_topic(

                topic,

                self.document_titles

            )

        )

        output = {

            "remembered_topic": topic,

            "rewritten_query": rewritten,

            "memory_status": status,

            "required_document": required_document,

            "trace": trace(state, "memory"),

        }

        if status == "clarification_required":

            output.update({

                "final_status": "clarification",

                "final_answer": (

                    "Please specify the document "

                    "or topic you are referring to."

                ),

                "sources": [],

            })

        return output

    def retrieve_node(self, state):

        attempt = state.get(

            "retrieval_attempts",

            0

        ) + 1

        used = set(

            state.get("previously_retrieved", [])

        )

        required_document = state.get(

            "required_document"

        )

        question = state["question"]

        topic = state["remembered_topic"]

        if attempt == 1:

            query = state["rewritten_query"]

        else:

            query = (

                topic

                + " | "

                + question

                + " | purpose details practices functions"

            )

        fitted = self.retriever.fit_query(

            query,

            topic,

            question

        )

        if fitted is None:

            return {

                "sources": [],

                "retrieval_attempts": attempt,

                "final_status": "abstain",

                "final_answer": (

                    "Question exceeds the supported "

                    "input length."

                ),

                "trace": trace(state, "retrieve"),

            }

        eligible = []

        for index, row in enumerate(self.rows):

            if (

                required_document

                and row["document_id"]

                != required_document

            ):

                continue

            if len(row["text"].split()) < 35:

                continue

            if row["chunk_id"] in used:

                continue

            eligible.append(index)

        if not eligible:

            return {

                "sources": [],

                "retrieval_attempts": attempt,

                "final_status": "abstain",

                "final_answer": (

                    "No additional eligible evidence found."

                ),

                "trace": trace(state, "retrieve"),

            }

        indices = np.asarray(

            eligible,

            dtype=np.int64

        )

        query_vector = self.retriever.encoder.encode(

            [fitted],

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=False

        )[0]

        dense = np.asarray(

            self.vectors @ query_vector,

            dtype=np.float64

        )

        lexical_query = question

        if question == topic:

            lexical_query += (

                " purpose overview functions outcomes"

            )

        if attempt == 2:

            lexical_query += (

                " definition practices requirements"

            )

        lexical = np.asarray(

            previous.bm25_scores(

                self.bm25,

                lexical_query

            ),

            dtype=np.float64

        )

        require(

            len(lexical) == len(self.rows),

            "BM25 score row mismatch"

        )

        require(

            np.all(np.isfinite(dense))

            and np.all(np.isfinite(lexical)),

            "Invalid retrieval scores"

        )

        dense_order = indices[

            np.argsort(

                -dense[indices],

                kind="stable"

            )

        ]

        lexical_order = indices[

            np.argsort(

                -lexical[indices],

                kind="stable"

            )

        ]

        fused = {}

        for rank, index in enumerate(

            dense_order,

            1

        ):

            fused[int(index)] = (

                1.0 / (60 + rank)

            )

        lexical_weight = (

            1.0 if attempt == 1 else 2.0

        )

        for rank, index in enumerate(

            lexical_order,

            1

        ):

            index = int(index)

            if lexical[index] > 0:

                fused[index] += (

                    lexical_weight / (60 + rank)

                )

        ranking = sorted(

            fused,

            key=lambda index: (

                -fused[index],

                index

            )

        )[:TOP_K]

        retrieved = []

        for index in ranking:

            row = self.rows[index]

            retrieved.append({

                "document_id": row["document_id"],

                "title": row["title"],

                "pdf_page": row["page_number"],

                "chunk_id": row["chunk_id"],

                "quote": row["text"],

            })

            used.add(row["chunk_id"])

        sources = prepare_sources(

            retrieved,

            self.lookup,

            self.documents

        )

        print(

            "Retrieval attempt:",

            attempt,

            "| Sources:",

            len(sources)

        )

        return {

            "sources": sources,

            "rewritten_query": fitted,

            "previously_retrieved": sorted(used),

            "retrieval_attempts": attempt,

            "final_status": "pending",

            "trace": trace(state, "retrieve"),

        }

    def generate_node(self, state):

        attempt_log = []

        result = corrected_generate_answer(

            state,

            state["sources"],

            attempt_log,

            state["case_id"]

        )

        for record in attempt_log:

            record["retrieval_attempt"] = (

                state["retrieval_attempts"]

            )

            self.generation_logs.append(record)

        return {

            "generation_result": result,

            "trace": trace(state, "generate"),

        }

    def verify_node(self, state):

        result = state["generation_result"]

        record = {

            "case_id": state["case_id"],

            "session_id": state["session_id"],

            "question": state["question"],

            "remembered_topic": (

                state["remembered_topic"]

            ),

            "answer": assemble_answer(result),

            "result": result,

        }

        audit = audit_record(

            record,

            state["sources"],

            self.document_titles

        )

        return {

            "audit": audit,

            "final_status": audit["final_status"],

            "final_answer": audit["final_answer"],

            "trace": trace(state, "verify"),

        }

    def finish_node(self, state):

        self.memory.save(

            state["session_id"],

            state["question"],

            state.get("remembered_topic", ""),

            state.get(

                "rewritten_query",

                state["question"]

            ),

            state["final_status"],

            state.get("sources", []),

        )

        return {

            "trace": trace(state, "finish"),

        }


def create_dashboard(path, records, summary):

    def e(value):

        return html.escape(

            str(value),

            quote=True

        )

    page = """<!doctype html>

<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
content="width=device-width,initial-scale=1">

<title>CiteVeyra AI | Agentic RAG Workflow</title>

<style>

body {
    background: #0b1220;
    color: #e2e8f0;
    font: 16px/1.7 Segoe UI, Arial, sans-serif;
    max-width: 1200px;
    margin: 35px auto;
    padding: 0 20px;
}

h1, h2, a {
    color: #67e8f9;
}

section {
    background: #131e30;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 24px;
    margin: 20px 0;
}

.trace {
    background: #1e293b;
    padding: 18px;
    border-radius: 10px;
    color: #67e8f9;
}

.answer {
    background: #164e63;
    padding: 18px;
    border-radius: 12px;
    white-space: pre-wrap;
}

.source {
    border-left: 4px solid #38bdf8;
    padding: 15px;
    margin: 15px 0;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

</style>

</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>LangGraph Agentic RAG Workflow</h2>

<p>
Stateful conditional orchestration with bounded retries.
Answers remain provisional pending semantic evaluation.
</p>

"""

    page += (

        '<section>'

        f'<h2>{e(summary["status"])}</h2>'

        f'<p>Graph executions: '

        f'{summary["graph_executions"]}</p>'

        f'<p>Successful finalizations: '

        f'{summary["successful_finalizations"]}</p>'

        f'<p>Controlled graph tests: '

        f'{summary["controlled_tests_passed"]}/5</p>'

        '</section>'

    )

    for row in records:

        page += (

            '<section>'

            f'<h2>{e(row["case_id"])}</h2>'

            f'<h3>{e(row["question"])}</h3>'

            f'<p>Session: {e(row["session_id"])}</p>'

            f'<p>Status: {e(row["final_status"])}</p>'

            f'<p>Required document: '

            f'{e(row.get("required_document"))}</p>'

            '<div class="trace">'

            + e(" → ".join(row["trace"]))

            + '</div>'

            '<h3>Final answer</h3>'

            f'<div class="answer">'

            f'{e(row["final_answer"])}</div>'

        )

        retained_ids = {

            point["source_id"]

            for point in row.get(

                "audit", {}

            ).get(

                "retained_claims", []

            )

        }

        for source in row.get("sources", []):

            if source["source_id"] not in retained_ids:

                continue

            page += (

                '<div class="source">'

                f'<b>{e(source["source_id"])} | '

                f'{e(source["title"])}</b>'

                f'<p>{e(source["quote"])}</p>'

                f'<a href="{e(source["pdf_link"])}">'

                f'Open PDF page '

                f'{source["pdf_page"]}</a>'

                '</div>'

            )

        page += '</section>'

    page += (

        '<section><h2>Execution Summary</h2>'

        '<pre>'

        + e(json.dumps(summary, indent=2))

        + '</pre></section></body></html>'

    )

    path.write_text(

        page,

        encoding="utf-8"

    )


def main():

    started = time.perf_counter()

    print("=" * 60)

    print("CITEVEYRA AI")

    print("STEP 35 - LANGGRAPH INTEGRATION")

    print("=" * 60)

    graph_tests()

    if "--self-test" in sys.argv:

        return

    print("\nVerifying existing corpus...")

    (

        rows,

        vectors,

        document_rows,

        model_path,

        tracked

    ) = previous.load_corpus()

    documents = previous.load_documents()

    digest_before = model_digest()

    require(

        digest_before == EXPECTED_DIGEST,

        "Unexpected local model digest"

    )

    run = OUTPUT / datetime.now().strftime(

        "run_%Y%m%d_%H%M%S_%f"

    )

    run.mkdir(

        parents=True,

        exist_ok=False

    )

    database = run / "agent_memory.sqlite"

    workflow = AgentWorkflow(

        rows,

        vectors,

        documents,

        model_path,

        database

    )

    cases = [

        {

            "case_id": "G001",

            "session_id": "SESSION_A",

            "question": (

                "Explain the NIST Cybersecurity "

                "Framework Version 2.0."

            ),

        },

        {

            "case_id": "G002",

            "session_id": "SESSION_B",

            "question": (

                "Explain the Secure Software "

                "Development Framework SSDF."

            ),

        },

        {

            "case_id": "G003",

            "session_id": "SESSION_A",

            "question": (

                "What about its Govern function?"

            ),

        },

        {

            "case_id": "G004",

            "session_id": "SESSION_C",

            "question": (

                "What about its purpose?"

            ),

        },

    ]

    records = []

    errors = []

    for index, case in enumerate(cases, 1):

        print(

            f'\n[{index}/{len(cases)}] '

            f'{case["question"]}'

        )

        try:

            result = workflow.graph.invoke(

                {

                    **case,

                    "trace": [],

                    "retrieval_attempts": 0,

                    "previously_retrieved": [],

                    "sources": [],

                },

                config={

                    "recursion_limit": 20

                }

            )

            records.append(result)

            print(

                "Execution path:",

                " -> ".join(result["trace"])

            )

            print(

                "Final status:",

                result["final_status"]

            )

            print(

                "Answer:",

                result["final_answer"]

            )

        except Exception as exc:

            errors.append({

                "case_id": case["case_id"],

                "error": str(exc),

            })

            print("EXECUTION ERROR:", exc)

    workflow.memory.close()

    reopened = ConversationMemory(database)

    persistence_verified = (

        reopened.count("SESSION_A") == 2

        and reopened.count("SESSION_B") == 1

        and reopened.count("SESSION_C") == 1

    )

    reopened.close()

    finalizations = sum(

        bool(row.get("trace"))

        and row["trace"][-1] == "finish"

        for row in records

    )

    bounded_retries = all(

        row["retrieval_attempts"]

        <= MAX_RETRIEVAL_ATTEMPTS

        for row in records

    )

    digest_unchanged = (

        model_digest() == digest_before

    )

    accepted_generations = sum(

        bool(log.get("accepted"))

        for log in workflow.generation_logs

    )

    status_counts = {}

    for row in records:

        status = row["final_status"]

        status_counts[status] = (

            status_counts.get(status, 0) + 1

        )

    clarification_verified = any(

        row["case_id"] == "G004"

        and row["final_status"] == "clarification"

        and "generate" not in row["trace"]

        for row in records

    )

    passed = (

        not errors

        and finalizations == len(cases)

        and persistence_verified

        and bounded_retries

        and digest_unchanged

        and clarification_verified

        and accepted_generations > 0

    )

    summary = {

        "project": "CiteVeyra AI",

        "step": 35,

        "langgraph_version": (

            importlib.metadata.version("langgraph")

        ),

        "documents": len(documents),

        "indexed_chunks": len(rows),

        "graph_nodes": 5,

        "graph_executions": len(cases),

        "successful_finalizations": finalizations,

        "execution_errors": len(errors),

        "final_status_counts": status_counts,

        "controlled_tests_passed": 5,

        "max_retrieval_attempts": (

            MAX_RETRIEVAL_ATTEMPTS

        ),

        "bounded_retries_verified": bounded_retries,

        "sqlite_persistence_verified": persistence_verified,

        "clarification_bypass_verified": (

            clarification_verified

        ),

        "llm_generation_attempts": len(

            workflow.generation_logs

        ),

        "valid_llm_generation_attempts": (

            accepted_generations

        ),

        "model_digest_unchanged": digest_unchanged,

        "new_model_download": False,

        "corpus_embeddings_regenerated": False,

        "heldout_questions_used": 0,

        "semantic_answer_accuracy_evaluated": False,

        "semantic_citation_entailment_evaluated": False,

        "stage_passed": passed,

        "status": (

            "LANGGRAPH_INTEGRATION_IMPLEMENTATION_PASSED"

            if passed

            else "REVIEW_REQUIRED"

        ),

        "processing_seconds": round(

            time.perf_counter() - started,

            2

        ),

    }

    save_json(

        run / "agent_workflow_results.json",

        records

    )

    save_json(

        run / "generation_attempt_log.json",

        workflow.generation_logs

    )

    save_json(

        run / "execution_errors.json",

        errors

    )

    save_json(

        run / "langgraph_summary.json",

        summary

    )

    metrics = [

        {

            "case_id": row["case_id"],

            "session_id": row["session_id"],

            "question": row["question"],

            "required_document": row.get(

                "required_document"

            ),

            "retrieval_attempts": row["retrieval_attempts"],

            "execution_path": " -> ".join(row["trace"]),

            "final_status": row["final_status"],

            "final_answer": row["final_answer"],

        }

        for row in records

    ]

    save_csv(

        run / "agent_workflow_metrics.csv",

        metrics,

        [

            "case_id",

            "session_id",

            "question",

            "required_document",

            "retrieval_attempts",

            "execution_path",

            "final_status",

            "final_answer"

        ]

    )

    try:

        mermaid = workflow.graph.get_graph().draw_mermaid()

        (run / "agent_workflow.mmd").write_text(

            mermaid,

            encoding="utf-8"

        )

    except Exception as exc:

        print(

            "Optional graph export unavailable:",

            exc

        )

    create_dashboard(

        run / "langgraph_dashboard.html",

        records,

        summary

    )

    print("\n" + "=" * 60)

    print("STEP 35 EXECUTION SUMMARY")

    print("=" * 60)

    print(

        json.dumps(

            summary,

            indent=2

        )

    )

    print("\nOutputs saved:", run)

    if sys.platform == "win32":

        try:

            webbrowser.open(

                (

                    run

                    / "langgraph_dashboard.html"

                ).as_uri()

            )

        except Exception as exc:

            print(

                "Dashboard saved; automatic opening failed:",

                exc

            )

    print(summary["status"])


if __name__ == "__main__":

    main()