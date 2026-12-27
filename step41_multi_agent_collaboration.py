
from __future__ import annotations

import argparse
import json
import time

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import TypedDict

from step37_intelligent_query_routing import (
    latest_verified_artifact,
    save_json,
    save_csv,
    esc,
)

from step38_autonomous_research_agent import (
    ResearchAgent,
    LLM_MODEL,
    EXPECTED_DIGEST,
)

from step38a_research_routing_fix import (
    CorrectedResearchRouter,
)

from step39_intelligent_analysis_agent import (
    analyze_record,
    model_digest,
    sha256_file,
)

from step40_intelligent_verification_agent import (
    verify_record,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = (
    ROOT / "outputs" / "multi_agent_collaboration"
)

PROJECT = "CiteVeyra AI"

MAX_RESEARCH_ROUNDS = 2


class AgentState(TypedDict, total=False):

    case_id: str
    session_id: str
    question: str
    route: str
    trace: list
    research_rounds: int
    research_result: dict
    analysis_result: dict
    verification_result: dict
    round_history: list
    final_status: str
    final_answer: str
    review_candidates: list
    execution_errors: list
    finalized: bool


def after_route(state):

    if state.get("route") == "clarification":

        return "finish"

    return "research"


def after_verification(state):

    if state.get("execution_errors"):

        return "finish"

    verification = state.get(
        "verification_result", {}
    )

    completeness = verification.get(
        "completeness"
    ) or {}

    retained = verification.get(
        "retained_findings", []
    )

    sufficient = bool(
        retained
        and completeness.get("assessment")
        == "complete"
        and not verification.get(
            "withheld_findings", []
        )
    )

    if sufficient:

        return "finish"

    if state.get(
        "research_rounds", 0
    ) < MAX_RESEARCH_ROUNDS:

        return "research"

    return "finish"


def final_policy(state):

    if state.get("execution_errors"):

        return (
            "execution_error",
            "The workflow encountered an execution error. "
            "No generated answer is published.",
            [],
        )

    if state.get("route") == "clarification":

        return (
            "clarification",
            "Please specify the document or research topic.",
            [],
        )

    verification = state.get(
        "verification_result", {}
    )

    retained = verification.get(
        "retained_findings", []
    )

    if not retained:

        return (
            "abstain",
            "Insufficient verified findings to publish "
            "a factual analytical answer.",
            [],
        )

    return (
        "human_review_required",
        "Provisional findings are available for review. "
        "Automatic factual answer publication is disabled "
        "because the model verifier has not demonstrated "
        "reliable independent semantic validation.",
        retained,
    )


def add_trace(state, node):

    return [
        *state.get("trace", []),
        node,
    ]


def controlled_tests():

    tests = {

        "normal_question_routes_to_research": (
            after_route({
                "route": "document_search",
            }) == "research"
        ),

        "clarification_bypasses_agents": (
            after_route({
                "route": "clarification",
            }) == "finish"
        ),

        "insufficient_evidence_triggers_retry": (
            after_verification({
                "research_rounds": 1,
                "verification_result": {
                    "retained_findings": [],
                },
            }) == "research"
        ),

        "retry_limit_enforced": (
            after_verification({
                "research_rounds": 2,
                "verification_result": {
                    "retained_findings": [],
                },
            }) == "finish"
        ),

        "complete_model_assessment_finishes": (
            after_verification({
                "research_rounds": 1,
                "verification_result": {
                    "retained_findings": [
                        {"claim": "Example"}
                    ],
                    "withheld_findings": [],
                    "completeness": {
                        "assessment": "complete",
                    },
                },
            }) == "finish"
        ),

        "clarification_policy": (
            final_policy({
                "route": "clarification",
            })[0] == "clarification"
        ),

        "insufficient_findings_abstain": (
            final_policy({
                "route": "document_search",
                "verification_result": {
                    "retained_findings": [],
                },
            })[0] == "abstain"
        ),

        "model_findings_require_human_review": (
            final_policy({
                "route": "document_search",
                "verification_result": {
                    "retained_findings": [
                        {"claim": "Example finding"}
                    ],
                },
            })[0] == "human_review_required"
        ),

        "execution_error_prevents_publication": (
            final_policy({
                "execution_errors": ["Example error"],
            })[0] == "execution_error"
        ),

        "error_terminates_retry": (
            after_verification({
                "research_rounds": 1,
                "execution_errors": ["Example error"],
            }) == "finish"
        ),
    }

    print("\nCONTROLLED TESTS")

    for name, passed in tests.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):

        raise RuntimeError(
            "Multi-agent controlled tests failed"
        )

    return tests


class MultiAgentWorkflow:

    def __init__(
        self,
        rows,
        retriever,
        titles,
    ):

        self.lookup = {
            row["chunk_id"]: row
            for row in rows
        }

        self.router = CorrectedResearchRouter(titles)

        self.research_agent = ResearchAgent(
            rows,
            retriever,
            titles,
        )

        self.research_agent.router = self.router

        self.graph = self.build_graph()

    def route_node(self, state):

        decision = self.router.classify(
            state["session_id"],
            state["question"],
        )

        return {
            "route": decision["route"],
            "trace": add_trace(state, "route"),
        }

    def research_node(self, state):

        round_number = (
            state.get("research_rounds", 0) + 1
        )

        question = state["question"]

        if round_number > 1:

            research_question = (
                question
                + " Find explicit definitions, "
                "specific functions, practical procedures "
                "and directly relevant source passages."
            )

        else:

            research_question = question

        result = self.research_agent.research(
            state["case_id"],
            state["session_id"],
            research_question,
        )

        # Keep the original task question for analysis.
        result["research_query_used"] = research_question

        result["question"] = question

        errors = [
            *state.get("execution_errors", []),
            *result.get("execution_errors", []),
        ]

        return {
            "research_rounds": round_number,
            "research_result": result,
            "execution_errors": errors,
            "trace": add_trace(state, "research"),
        }

    def analyze_node(self, state):

        analysis = analyze_record(
            state["research_result"],
            self.lookup,
        )

        return {
            "analysis_result": analysis,
            "trace": add_trace(state, "analysis"),
        }

    def verify_node(self, state):

        verification = verify_record(
            state["analysis_result"],
            self.lookup,
        )

        research = state["research_result"]

        analysis = state["analysis_result"]

        history = [
            *state.get("round_history", []),
            {
                "round": state["research_rounds"],
                "research": research,
                "analysis": analysis,
                "verification": verification,
            },
        ]

        return {
            "verification_result": verification,
            "round_history": history,
            "trace": add_trace(state, "verification"),
        }

    def finish_node(self, state):

        status, answer, candidates = final_policy(state)

        return {
            "final_status": status,
            "final_answer": answer,
            "review_candidates": candidates,
            "finalized": True,
            "trace": add_trace(state, "finish"),
        }

    def build_graph(self):

        from langgraph.graph import (
            StateGraph,
            START,
            END,
        )

        graph = StateGraph(AgentState)

        graph.add_node(
            "route",
            self.route_node,
        )

        graph.add_node(
            "research",
            self.research_node,
        )

        graph.add_node(
            "analysis",
            self.analyze_node,
        )

        graph.add_node(
            "verification",
            self.verify_node,
        )

        graph.add_node(
            "finish",
            self.finish_node,
        )

        graph.add_edge(START, "route")

        graph.add_conditional_edges(
            "route",
            after_route,
            {
                "research": "research",
                "finish": "finish",
            },
        )

        graph.add_edge(
            "research",
            "analysis",
        )

        graph.add_edge(
            "analysis",
            "verification",
        )

        graph.add_conditional_edges(
            "verification",
            after_verification,
            {
                "research": "research",
                "finish": "finish",
            },
        )

        graph.add_edge("finish", END)

        return graph.compile()

    def invoke(self, case_id, session_id, question):

        started = time.perf_counter()

        initial = {
            "case_id": case_id,
            "session_id": session_id,
            "question": question,
            "trace": [],
            "research_rounds": 0,
            "round_history": [],
            "execution_errors": [],
            "finalized": False,
        }

        try:

            result = self.graph.invoke(
                initial,
                config={
                    "recursion_limit": 20,
                },
            )

        except Exception as exc:

            result = {
                **initial,
                "final_status": "execution_error",
                "final_answer": (
                    "Workflow execution failed. "
                    "No factual answer published."
                ),
                "review_candidates": [],
                "execution_errors": [str(exc)],
                "finalized": False,
            }

        result["latency_seconds"] = round(
            time.perf_counter() - started,
            4,
        )

        return result


def demonstration_cases():

    return [
        (
            "MA001",
            "SESSION_A",
            "Explain the main functions of the "
            "NIST Cybersecurity Framework 2.0.",
        ),
        (
            "MA002",
            "SESSION_B",
            "How does the Secure Software Development "
            "Framework organize its practices?",
        ),
        (
            "MA003",
            "SESSION_C",
            "Explain zero trust architecture and "
            "its relationship to cybersecurity risk.",
        ),
        (
            "MA004",
            "SESSION_D",
            "What about its purpose?",
        ),
    ]


def build_dashboard(path, summary, results):

    sections = []

    for result in results:

        history_cards = []

        for item in result.get("round_history", []):

            research = item["research"]

            analysis = item["analysis"]

            verification = item["verification"]

            queries = "".join(
                f"<li>{esc(query)}</li>"
                for query in research["research_plan"]
            )

            source_links = "".join(
                f"<li><a href="
                f"'{esc(source.get('pdf_link', ''))}'>"
                f"{esc(source['title'])} — "
                f"PDF page {esc(source['pdf_page'])}"
                f"</a></li>"
                for source in research["citations"]
            )

            history_cards.append(f"""
            <div class="round">
            <h3>Research round {item['round']}</h3>
            <p>Planning mode:
            {esc(research['planning_mode'])}</p>
            <ol>{queries}</ol>
            <p>Evidence citations:
            {len(research['citations'])}</p>
            <p>Analysis status:
            {esc(analysis['status'])}</p>
            <p>Generated findings:
            {len(analysis['findings'])}</p>
            <p>Model-supported findings:
            {len(verification['retained_findings'])}</p>
            <p>Withheld findings:
            {len(verification['withheld_findings'])}</p>
            <details>
            <summary>Research source references</summary>
            <ul>{source_links}</ul>
            </details>
            </div>
            """)

        candidates = []

        for finding in result.get(
            "review_candidates", []
        ):

            candidates.append(f"""
            <div class="review">
            <strong>Human review required</strong>
            <p>{esc(finding['claim'])}</p>
            <p>Sources:
            {esc(finding['source_ids'])}</p>
            </div>
            """)

        if result.get("review_candidates"):

            candidates.append(
                "<p>Source IDs correspond to the "
                "last research round.</p>"
            )

        sections.append(f"""
        <article>
        <small>{esc(result['case_id'])}</small>
        <h2>{esc(result['question'])}</h2>
        <span class="tag">
        {esc(result.get('final_status','unknown'))}
        </span>
        <p class="trace">
        {esc(' → '.join(result.get('trace',[])))}
        </p>
        <p>Research rounds:
        {result.get('research_rounds',0)}</p>
        <h3>Final response</h3>
        <pre>{esc(result['final_answer'])}</pre>
        {''.join(candidates)}
        <details>
        <summary>Agent execution history</summary>
        {''.join(history_cards)}
        </details>
        </article>
        """)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CiteVeyra AI | Multi-Agent Collaboration</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f6fa;color:#19283a;
font-family:Segoe UI,Arial,sans-serif}}
header{{background:#10283f;color:white;padding:35px 5%}}
main{{max-width:1150px;margin:auto;padding:24px}}
h1{{margin:0;font-size:36px}}
h2{{font-size:21px}}
.metrics{{display:grid;gap:15px;
grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}}
.metric,article{{background:white;padding:22px;
border:1px solid #dce5ee;border-radius:12px;
margin-bottom:16px}}
.number{{font-size:34px;font-weight:bold;color:#087e82}}
.tag{{display:inline-block;background:#e0f4f1;
color:#076a70;padding:7px 13px;border-radius:20px}}
.trace{{color:#087e82;font-weight:600;line-height:1.8}}
.round{{background:#f1f6fa;padding:18px;
border-radius:8px;margin:12px 0}}
.review{{background:#fff6df;border-left:4px solid #c78b19;
padding:16px;margin:12px 0}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;
background:#f0f4f8;padding:15px}}
summary,a{{color:#087e82}}
summary{{cursor:pointer}}
</style>
</head>
<body>
<header>
<h1>CiteVeyra AI</h1>
<h2>Multi-Agent Collaboration</h2>
<p>Beyond documents. Grounded in evidence.</p>
</header>
<main>
<h3>{esc(summary['status'])}</h3>
<div class="metrics">
<div class="metric">Agent nodes
<div class="number">{summary['graph_nodes']}</div></div>
<div class="metric">Graph executions
<div class="number">{summary['graph_executions']}</div></div>
<div class="metric">Successful finalizations
<div class="number">{summary['successful_finalizations']}</div></div>
<div class="metric">Research rounds
<div class="number">{summary['total_research_rounds']}</div></div>
</div>
<p>
<a href="multi_agent_results.json">JSON results</a> |
<a href="multi_agent_metrics.csv">CSV metrics</a> |
<a href="multi_agent_summary.json">Summary</a> |
<a href="multi_agent_workflow.mmd">Workflow graph</a>
</p>
{''.join(sections)}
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

    started = time.perf_counter()

    print("=" * 60)
    print("CITEVEYRA AI")
    print("STEP 41 - MULTI-AGENT COLLABORATION")
    print("=" * 60)

    tests = controlled_tests()

    if args.self_test:

        print("\nALL CONTROLLED TESTS PASSED")
        return

    prior_summary_path = latest_verified_artifact(
        "intelligent_verification",
        "verification_agent_summary.json",
        "verification_agent_summary.json",
    )

    prior_hash = sha256_file(
        prior_summary_path
    )

    prior_summary = json.loads(
        prior_summary_path.read_text(
            encoding="utf-8-sig"
        )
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

    from importlib.metadata import version

    rows, vectors, document_rows, model_path, tracked = (
        load_corpus()
    )

    documents = load_documents()

    titles = {
        row["document_id"]: row["title"]
        for row in rows
    }

    print(f"\nDocuments: {len(documents)}")
    print(f"Indexed chunks: {len(rows)}")
    print(f"Local LLM: {LLM_MODEL}")
    print(f"LangGraph: {version('langgraph')}")

    retriever = ContextualRetriever(
        rows,
        vectors,
        documents,
        model_path,
    )

    workflow = MultiAgentWorkflow(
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
    round_metrics = []

    for case_id, session_id, question in (
        demonstration_cases()
    ):

        print("\n" + "-" * 60)
        print(f"{case_id} | {question}")

        result = workflow.invoke(
            case_id,
            session_id,
            question,
        )

        results.append(result)

        print(
            "Workflow: "
            + " -> ".join(result["trace"])
        )

        print(
            f"Research rounds: "
            f"{result.get('research_rounds', 0)}"
        )

        print(
            f"Final status: {result['final_status']}"
        )

        print(
            f"Latency: {result['latency_seconds']} s"
        )

        if result.get("execution_errors"):

            print(
                f"Errors: {result['execution_errors']}"
            )

        metrics.append({
            "case_id": case_id,
            "question": question,
            "final_status": result["final_status"],
            "research_rounds": result.get(
                "research_rounds", 0
            ),
            "review_candidates": len(
                result.get("review_candidates", [])
            ),
            "finalized": result.get(
                "finalized", False
            ),
            "execution_errors": len(
                result.get("execution_errors", [])
            ),
            "latency_seconds":
                result["latency_seconds"],
            "trace": " -> ".join(result["trace"]),
        })

        for item in result.get("round_history", []):

            round_metrics.append({
                "case_id": case_id,
                "research_round": item["round"],
                "planning_mode":
                    item["research"]["planning_mode"],
                "search_executions": len(
                    item["research"]["search_results"]
                ),
                "research_citations": len(
                    item["research"]["citations"]
                ),
                "analysis_findings": len(
                    item["analysis"]["findings"]
                ),
                "model_supported_findings": len(
                    item["verification"]["retained_findings"]
                ),
                "withheld_findings": len(
                    item["verification"]["withheld_findings"]
                ),
            })

    status_counts = Counter(
        result["final_status"]
        for result in results
    )

    finalized = sum(
        result.get("finalized", False)
        for result in results
    )

    errors = sum(
        len(result.get("execution_errors", []))
        for result in results
    )

    bounded = all(
        result.get("research_rounds", 0)
        <= MAX_RESEARCH_ROUNDS
        for result in results
    )

    clarification_verified = all(
        result["trace"] == ["route", "finish"]
        and result["research_rounds"] == 0
        for result in results
        if result["final_status"] == "clarification"
    ) and status_counts["clarification"] == 1

    policy_verified = all(
        result["final_status"] in {
            "abstain",
            "clarification",
            "human_review_required",
            "execution_error",
        }
        for result in results
    )

    digest_unchanged = (
        model_digest() == digest_before
    )

    artifact_preserved = (
        sha256_file(prior_summary_path)
        == prior_hash
    )

    actual_agent_execution = (
        len(round_metrics) >= 3
        and sum(
            item["search_executions"]
            for item in round_metrics
        ) > 0
    )

    passed = bool(
        all(tests.values())
        and errors == 0
        and finalized == len(results)
        and bounded
        and clarification_verified
        and policy_verified
        and actual_agent_execution
        and digest_unchanged
        and artifact_preserved
    )

    summary = {
        "project": PROJECT,
        "step": 41,
        "documents": len(documents),
        "indexed_chunks": len(rows),
        "langgraph_version": version("langgraph"),
        "graph_nodes": 5,
        "graph_executions": len(results),
        "successful_finalizations": finalized,
        "final_status_counts": dict(status_counts),
        "total_research_rounds": len(round_metrics),
        "queries_retried": sum(
            result.get("research_rounds", 0) > 1
            for result in results
        ),
        "total_search_executions": sum(
            item["search_executions"]
            for item in round_metrics
        ),
        "total_research_citations": sum(
            item["research_citations"]
            for item in round_metrics
        ),
        "total_analysis_findings": sum(
            item["analysis_findings"]
            for item in round_metrics
        ),
        "review_candidates": sum(
            len(result.get("review_candidates", []))
            for result in results
        ),
        "execution_errors": errors,
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests": tests,
        "max_research_rounds": MAX_RESEARCH_ROUNDS,
        "bounded_retries_verified": bounded,
        "clarification_bypass_verified":
            clarification_verified,
        "real_agent_execution_verified":
            actual_agent_execution,
        "conservative_publication_policy_verified":
            policy_verified,
        "automatic_factual_answer_publication": False,
        "prior_verifier_semantic_control_match_pct":
            prior_summary.get("semantic_control_match_pct"),
        "human_review_required_for_model_findings": True,
        "local_llm_model": LLM_MODEL,
        "model_digest_unchanged": digest_unchanged,
        "original_verification_artifact_preserved":
            artifact_preserved,
        "new_model_download_requested": False,
        "corpus_embeddings_regenerated": False,
        "heldout_questions_used": 0,
        "independent_semantic_accuracy_evaluated": False,
        "stage_passed": passed,
        "status": (
            "MULTI_AGENT_COLLABORATION_IMPLEMENTATION_PASSED"
            if passed else "REVIEW_REQUIRED"
        ),
        "scope": (
            "Actual LangGraph orchestration of research, "
            "analysis and verification agents with "
            "bounded retries and conservative final "
            "response control. Model findings are "
            "human-review candidates, not independently "
            "verified factual answers."
        ),
        "processing_seconds": round(
            time.perf_counter() - started,
            2,
        ),
    }

    save_json(
        run / "multi_agent_results.json",
        results,
    )

    save_json(
        run / "multi_agent_summary.json",
        summary,
    )

    save_csv(
        run / "multi_agent_metrics.csv",
        metrics,
    )

    save_csv(
        run / "agent_round_metrics.csv",
        round_metrics,
    )

    (run / "multi_agent_workflow.mmd").write_text(
        workflow.graph.get_graph().draw_mermaid(),
        encoding="utf-8",
    )

    build_dashboard(
        run / "multi_agent_dashboard.html",
        summary,
        results,
    )

    print("\n" + "=" * 60)
    print("STEP 41 EXECUTION SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print(f"\nOutputs saved: {run}")
    print(summary["status"])


if __name__ == "__main__":
    main()
