import html
import json
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path
from typing import TypedDict, Any
from collections import Counter

from langgraph.graph import StateGraph, START, END

import step27_multi_document_qa as previous

from step28_cross_document_reasoning import (
    request_json,
    LLM_MODEL,
)

from step29_document_summarization import (
    save_json,
    save_csv,
)

from step31_contradiction_detection import (
    model_digest,
    EXPECTED_DIGEST,
)

from step32_conversational_memory import (
    ContextualRetriever,
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "intelligent_tool_calling"

FIELDS = {

    "list_documents": set(),

    "search_documents": {"query"},

    "get_document_summary": {"document_id"},

    "get_source_page": {

        "document_id",

        "page_number"

    },

    "compare_versions": set(),

    "clarify": set(),

}


DESCRIPTIONS = {

    "list_documents": (

        "List all available indexed PDF documents."

    ),

    "search_documents": (

        "Search indexed document passages for a topic."

    ),

    "get_document_summary": (

        "Get the saved extractive summary of a document ID."

    ),

    "get_source_page": (

        "Retrieve indexed passages on a specified PDF page."

    ),

    "compare_versions": (

        "Get existing comparison results for CSF 1.1 "

        "2018 versus CSF 2.0 2024."

    ),

    "clarify": (

        "Ask for clarification if the request is ambiguous."

    ),

}


class ToolState(TypedDict, total=False):

    case_id: str

    question: str

    tool: str

    arguments: dict

    selection_mode: str

    result: Any

    error: str

    trace: list


def require(condition, message):

    if not condition:

        raise ValueError(message)


def read_json(path):

    return json.loads(

        path.read_text(

            encoding="utf-8-sig"

        )

    )


def read_jsonl(path):

    return [

        json.loads(line)

        for line in path.read_text(

            encoding="utf-8-sig"

        ).splitlines()

        if line.strip()

    ]


def latest_completed(folder, summary_name):

    require(

        folder.is_dir(),

        f"Missing output folder: {folder}"

    )

    for run in sorted(

        folder.glob("run_*"),

        reverse=True

    ):

        summary = run / summary_name

        if summary.is_file():

            if read_json(summary).get("stage_passed"):

                return run

    raise ValueError(

        f"No completed run found in {folder}"

    )


def validate_tool(name, arguments, pages):

    require(

        isinstance(name, str)

        and name in FIELDS,

        "Unknown or prohibited tool"

    )

    require(

        isinstance(arguments, dict)

        and set(arguments) == FIELDS[name],

        "Unexpected tool arguments"

    )

    if "document_id" in arguments:

        document_id = arguments["document_id"]

        require(

            isinstance(document_id, str)

            and document_id in pages,

            "Unknown document ID"

        )

    if "page_number" in arguments:

        page = arguments["page_number"]

        require(

            type(page) is int

            and 1 <= page <= pages[

                arguments["document_id"]

            ],

            "Invalid PDF page"

        )

    if "query" in arguments:

        query = arguments["query"]

        require(

            isinstance(query, str)

            and 1 <= len(query.strip()) <= 500,

            "Invalid search query"

        )

    return name, arguments


def controlled_tests():

    pages = {"DOC004": 32}

    assert validate_tool(

        "list_documents",

        {},

        pages

    )[0] == "list_documents"

    print("PASS - document_list_tool")

    assert validate_tool(

        "get_source_page",

        {

            "document_id": "DOC004",

            "page_number": 10,

        },

        pages

    )[0] == "get_source_page"

    print("PASS - valid_page_arguments")

    assert validate_tool(

        "get_document_summary",

        {"document_id": "DOC004"},

        pages

    )[0] == "get_document_summary"

    print("PASS - valid_summary_arguments")

    invalid = [

        (

            "unknown_tool_rejected",

            "shell",

            {}

        ),

        (

            "out_of_range_page_rejected",

            "get_source_page",

            {

                "document_id": "DOC004",

                "page_number": 33,

            }

        ),

        (

            "boolean_page_rejected",

            "get_source_page",

            {

                "document_id": "DOC004",

                "page_number": True,

            }

        ),

        (

            "invalid_document_rejected",

            "get_document_summary",

            {

                "document_id": "../../secret"

            }

        ),

        (

            "unexpected_argument_rejected",

            "list_documents",

            {

                "command": "dir"

            }

        ),

    ]

    for test, tool, arguments in invalid:

        try:

            validate_tool(

                tool,

                arguments,

                pages

            )

        except ValueError:

            print("PASS -", test)

        else:

            raise AssertionError(test)

    print("\nALL 8 CONTROLLED TESTS PASSED")


class ToolRegistry:

    def __init__(

        self,

        rows,

        vectors,

        documents,

        model_path

    ):

        self.rows = rows

        self.documents = documents

        self.pages = {

            doc_id: int(document["page_count"])

            for doc_id, document in documents.items()

        }

        self.titles = {

            row["document_id"]: row["title"]

            for row in rows

        }

        self.lookup = {

            row["chunk_id"]: row

            for row in rows

        }

        self.retriever = ContextualRetriever(

            rows,

            vectors,

            documents,

            model_path

        )

        summary_run = latest_completed(

            ROOT / "outputs" / "document_summarization",

            "document_summarization_summary.json"

        )

        self.summaries = {

            row["document_id"]: row

            for row in read_jsonl(

                summary_run / "document_summaries.jsonl"

            )

        }

        comparison_run = latest_completed(

            ROOT / "outputs" / "document_version_comparison",

            "version_comparison_summary.json"

        )

        self.comparison = read_json(

            comparison_run

            / "version_comparison_summary.json"

        )

        self.handlers = {

            "list_documents": self.list_documents,

            "search_documents": self.search_documents,

            "get_document_summary": self.get_document_summary,

            "get_source_page": self.get_source_page,

            "compare_versions": self.compare_versions,

            "clarify": self.clarify,

        }

    def definitions(self):

        definitions = []

        properties = {

            "document_id": {

                "type": "string",

                "enum": sorted(self.pages),

            },

            "page_number": {

                "type": "integer",

                "minimum": 1,

            },

            "query": {

                "type": "string"

            },

        }

        for name, fields in FIELDS.items():

            definitions.append({

                "type": "function",

                "function": {

                    "name": name,

                    "description": DESCRIPTIONS[name],

                    "parameters": {

                        "type": "object",

                        "properties": {

                            key: properties[key]

                            for key in sorted(fields)

                        },

                        "required": sorted(fields),

                        "additionalProperties": False,

                    },

                },

            })

        return definitions

    def list_documents(self):

        return {

            "document_count": len(self.documents),

            "documents": [

                {

                    "document_id": doc_id,

                    "title": self.titles[doc_id],

                    "pdf_pages": self.pages[doc_id],

                }

                for doc_id in sorted(self.documents)

            ],

        }

    def search_documents(self, query):

        require(

            self.retriever.token_count(query)

            <= self.retriever.token_limit,

            "Search query exceeds embedding token limit"

        )

        return {

            "query": query,

            "evidence": self.retriever.retrieve(query),

            "scope": (

                "Native-text retrieval, "

                "not a generated factual answer."

            ),

        }

    def get_document_summary(self, document_id):

        require(

            document_id in self.summaries,

            "Document summary not available"

        )

        record = self.summaries[document_id]

        require(

            record["status"] == "completed",

            "Document summary requires review"

        )

        for citation in record["citations"]:

            row = self.lookup[citation["chunk_id"]]

            require(

                row["document_id"] == document_id,

                "Summary document mismatch"

            )

            require(

                int(row["page_number"])

                == int(citation["pdf_page"]),

                "Summary page mismatch"

            )

            require(

                row["text"][

                    citation["start_char"]:

                    citation["end_char_exclusive"]

                ] == citation["quote"],

                "Summary source text mismatch"

            )

        return {

            "document_id": document_id,

            "title": record["title"],

            "summary": record["citations"],

            "exact_chunk_quotes_verified": True,

        }

    def get_source_page(

        self,

        document_id,

        page_number

    ):

        passages = [

            {

                "chunk_id": row["chunk_id"],

                "quote": row["text"],

                "pdf_page": page_number,

            }

            for row in self.rows

            if row["document_id"] == document_id

            and int(row["page_number"]) == page_number

        ]

        return {

            "document_id": document_id,

            "title": self.titles[document_id],

            "pdf_page": page_number,

            "indexed_passage_count": len(passages),

            "passages": passages[:10],

            "passage_limit": 10,

            "pdf_link": (

                Path(

                    self.documents[document_id]["path"]

                ).resolve().as_uri()

                + f"#page={page_number}"

            ),

            "scope": (

                "Indexed native-text passages only, "

                "not full-page OCR or table reconstruction."

            ),

        }

    def compare_versions(self):

        return {

            "old_title": self.comparison["old_title"],

            "new_title": self.comparison["new_title"],

            "aligned_pairs": (

                self.comparison["aligned_pairs"]

            ),

            "different_word_sequence_pairs": (

                self.comparison[

                    "different_word_sequence_pairs"

                ]

            ),

            "unmatched_old_candidates": (

                self.comparison[

                    "unmatched_old_candidates"

                ]

            ),

            "unmatched_new_candidates": (

                self.comparison[

                    "unmatched_new_candidates"

                ]

            ),

            "scope": (

                "Candidate text alignments, not verified "

                "document-wide policy changes."

            ),

        }

    def clarify(self):

        return {

            "status": "clarification_required",

            "message": (

                "Please specify the document, page, "

                "or search topic."

            ),

        }

    def execute(self, tool, arguments):

        name, args = validate_tool(

            tool,

            arguments,

            self.pages

        )

        # Only allowlisted Python handlers are executable.

        handler = self.handlers[name]

        return handler(**args)


class ToolPlanner:

    def __init__(self, registry):

        self.registry = registry

        self.logs = []

        self.native_enabled = True

    def native_call(self, question, case_id):

        log = {

            "case_id": case_id,

            "mode": "native_ollama_tool_call",

        }

        try:

            response = request_json(

                "/api/chat",

                {

                    "model": LLM_MODEL,

                    "stream": False,

                    "tools": self.registry.definitions(),

                    "messages": [

                        {

                            "role": "system",

                            "content": (

                                "Select exactly one supplied tool. "

                                "Do not answer without a tool. "

                                "If the request lacks a topic, "

                                "document or necessary identifier, "

                                "use clarify."

                            ),

                        },

                        {

                            "role": "user",

                            "content": question,

                        },

                    ],

                    "options": {

                        "temperature": 0,

                        "num_ctx": 4096,

                        "num_predict": 256,

                    },

                },

                timeout=180

            )

            message = response["message"]

            log["raw_response"] = message

            calls = message.get("tool_calls") or []

            require(

                len(calls) == 1,

                "Expected exactly one native tool call"

            )

            function = calls[0]["function"]

            arguments = function["arguments"]

            if isinstance(arguments, str):

                arguments = json.loads(arguments)

            name, arguments = validate_tool(

                function["name"],

                arguments,

                self.registry.pages

            )

            log["accepted"] = True

            self.logs.append(log)

            return name, arguments, "native"

        except Exception as exc:

            log["accepted"] = False

            log["error"] = str(exc)

            self.logs.append(log)

            error_text = str(exc).lower()

            if (

                "does not support tools" in error_text

                or "http error 400" in error_text

            ):

                self.native_enabled = False

            return None

    def structured_call(self, question, case_id):

        schema = {

            "type": "object",

            "properties": {

                "tool": {

                    "type": "string",

                    "enum": sorted(FIELDS),

                },

                "query": {

                    "type": "string"

                },

                "document_id": {

                    "type": "string"

                },

                "page_number": {

                    "type": "integer"

                },

            },

            "required": [

                "tool",

                "query",

                "document_id",

                "page_number",

            ],

            "additionalProperties": False,

        }

        prompt = (

            "Select a single tool for the request.\n"

            "Use empty strings and page_number 0 "

            "for unused arguments.\n"

            "Use only known document IDs.\n"

            "Do not execute arbitrary commands.\n"

            "Select clarify when essential information "

            "is missing.\n\n"

            "Available tools:\n"

            + json.dumps(DESCRIPTIONS)

            + "\nKnown document IDs:\n"

            + json.dumps(sorted(self.registry.pages))

            + "\nUser request:\n"

            + question

        )

        for attempt in range(1, 3):

            log = {

                "case_id": case_id,

                "mode": "structured_tool_selection",

                "attempt": attempt,

            }

            try:

                response = request_json(

                    "/api/chat",

                    {

                        "model": LLM_MODEL,

                        "stream": False,

                        "format": schema,

                        "messages": [

                            {

                                "role": "user",

                                "content": prompt,

                            }

                        ],

                        "options": {

                            "temperature": 0,

                            "num_ctx": 4096,

                            "num_predict": 256,

                        },

                    },

                    timeout=180

                )

                raw_text = response["message"]["content"]

                log["raw_response"] = raw_text

                require(

                    response.get("done_reason") != "length",

                    "Tool plan reached generation limit"

                )

                raw = json.loads(raw_text)

                require(

                    isinstance(raw, dict)

                    and set(raw) == {

                        "tool",

                        "query",

                        "document_id",

                        "page_number",

                    },

                    "Invalid structured tool plan"

                )

                name = raw["tool"]

                require(

                    isinstance(name, str)

                    and name in FIELDS,

                    "Unknown tool"

                )

                arguments = {

                    field: raw[field]

                    for field in FIELDS[name]

                }

                name, arguments = validate_tool(

                    name,

                    arguments,

                    self.registry.pages

                )

                log["accepted"] = True

                self.logs.append(log)

                return name, arguments, "structured_json"

            except Exception as exc:

                log["accepted"] = False

                log["error"] = str(exc)

                self.logs.append(log)

                prompt += (

                    "\nReturn valid JSON with known tool "

                    "and correct argument types."

                )

        return None

    def select(self, question, case_id):

        if self.native_enabled:

            plan = self.native_call(

                question,

                case_id

            )

            if plan is not None:

                return plan

        return self.structured_call(

            question,

            case_id

        )


def build_agent(registry, planner):

    def plan_node(state):

        plan = planner.select(

            state["question"],

            state["case_id"]

        )

        if plan is None:

            return {

                "tool": "clarify",

                "arguments": {},

                "selection_mode": "safe_fallback",

                "trace": state["trace"] + ["plan"],

            }

        name, arguments, mode = plan

        return {

            "tool": name,

            "arguments": arguments,

            "selection_mode": mode,

            "trace": state["trace"] + ["plan"],

        }

    def execute_node(state):

        try:

            result = registry.execute(

                state["tool"],

                state["arguments"]

            )

            return {

                "result": result,

                "error": "",

                "trace": state["trace"] + ["execute"],

            }

        except Exception as exc:

            return {

                "result": None,

                "error": str(exc),

                "trace": state["trace"] + ["execute"],

            }

    def finish_node(state):

        return {

            "trace": state["trace"] + ["finish"],

        }

    graph = StateGraph(ToolState)

    graph.add_node("plan", plan_node)

    graph.add_node("execute", execute_node)

    graph.add_node("finish", finish_node)

    graph.add_edge(START, "plan")

    graph.add_edge("plan", "execute")

    graph.add_edge("execute", "finish")

    graph.add_edge("finish", END)

    return graph.compile()


def demonstration():

    return [

        {

            "case_id": "T001",

            "question": "List all available PDF documents.",

            "expected_tool": "list_documents",

            "expected_arguments": {},

        },

        {

            "case_id": "T002",

            "question": "Get the saved summary of DOC012.",

            "expected_tool": "get_document_summary",

            "expected_arguments": {

                "document_id": "DOC012"

            },

        },

        {

            "case_id": "T003",

            "question": "Open indexed PDF page 10 of DOC004.",

            "expected_tool": "get_source_page",

            "expected_arguments": {

                "document_id": "DOC004",

                "page_number": 10,

            },

        },

        {

            "case_id": "T004",

            "question": (

                "Show the existing comparison of "

                "CSF 2018 and CSF 2024."

            ),

            "expected_tool": "compare_versions",

            "expected_arguments": {},

        },

        {

            "case_id": "T005",

            "question": (

                "Search relevant document passages "

                "about security incident recovery."

            ),

            "expected_tool": "search_documents",

            "expected_arguments": None,

        },

        {

            "case_id": "T006",

            "question": "Show it.",

            "expected_tool": "clarify",

            "expected_arguments": {},

        },

    ]


def dashboard(path, records, summary):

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

<title>CiteVeyra AI | Intelligent Tool Calling</title>

<style>

body {
    background: #0b1220;
    color: #e2e8f0;
    font: 16px/1.7 Segoe UI, Arial, sans-serif;
    max-width: 1100px;
    margin: 35px auto;
    padding: 0 20px;
}

h1, h2, h3 {
    color: #67e8f9;
}

section {
    background: #131e30;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 24px;
    margin: 20px 0;
}

.tool {
    background: #164e63;
    padding: 18px;
    border-radius: 10px;
}

pre {
    background: #1e293b;
    padding: 15px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    border-radius: 8px;
}

summary {
    cursor: pointer;
    color: #67e8f9;
}

</style>

</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>Intelligent Tool Calling</h2>

<p>
Allowlisted read-only local tools.
Tool-selection diagnostics are not held-out accuracy.
</p>

"""

    page += (

        '<section>'

        f'<h2>{e(summary["status"])}</h2>'

        f'<p>Registered tools: {summary["registered_tools"]}</p>'

        f'<p>Completed executions: '

        f'{summary["successful_executions"]}</p>'

        f'<p>Expected tool matches: '

        f'{summary["expected_tool_matches"]}</p>'

        '</section>'

    )

    for row in records:

        page += (

            '<section>'

            f'<h2>{e(row["case_id"])}</h2>'

            f'<h3>{e(row["question"])}</h3>'

            '<div class="tool">'

            f'<p>Selected tool: {e(row["tool"])}</p>'

            f'<p>Selection mode: {e(row["selection_mode"])}</p>'

            f'<p>Execution path: '

            f'{e(" → ".join(row["trace"]))}</p>'

            '</div>'

            f'<p>Expected tool: {e(row["expected_tool"])}</p>'

            f'<p>Match: {e(row["expected_tool_match"])}</p>'

            '<h3>Arguments</h3>'

            f'<pre>{e(json.dumps(row["arguments"], indent=2))}</pre>'

            '<details open>'

            '<summary>Actual tool result</summary>'

            f'<pre>{e(json.dumps(row["result"], indent=2))}</pre>'

            '</details>'

            f'<p>{e(row.get("error", ""))}</p>'

            '</section>'

        )

    page += (

        '<section><h2>Execution Summary</h2>'

        f'<pre>{e(json.dumps(summary, indent=2))}</pre>'

        '</section></body></html>'

    )

    path.write_text(

        page,

        encoding="utf-8"

    )


def main():

    started = time.perf_counter()

    print("=" * 60)

    print("CITEVEYRA AI")

    print("STEP 36 - INTELLIGENT TOOL CALLING")

    print("=" * 60)

    controlled_tests()

    if "--self-test" in sys.argv:

        return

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

    registry = ToolRegistry(

        rows,

        vectors,

        documents,

        model_path

    )

    planner = ToolPlanner(registry)

    graph = build_agent(

        registry,

        planner

    )

    print("\nRegistered tools:", len(registry.handlers))

    records = []

    errors = []

    cases = demonstration()

    for i, case in enumerate(cases, 1):

        print(

            f'\n[{i}/{len(cases)}] '

            f'{case["question"]}'

        )

        try:

            result = graph.invoke(

                {

                    "case_id": case["case_id"],

                    "question": case["question"],

                    "trace": [],

                },

                config={

                    "recursion_limit": 10

                }

            )

            result["expected_tool"] = case["expected_tool"]

            result["expected_tool_match"] = (

                result["tool"] == case["expected_tool"]

            )

            result["expected_argument_match"] = (

                result["arguments"]

                == case["expected_arguments"]

                if case["expected_arguments"] is not None

                else None

            )

            records.append(result)

            print("Selected tool:", result["tool"])

            print("Arguments:", result["arguments"])

            print("Mode:", result["selection_mode"])

            print("Error:", result["error"] or "None")

        except Exception as exc:

            errors.append({

                "case_id": case["case_id"],

                "error": str(exc),

            })

            print("EXECUTION ERROR:", exc)

    successful = sum(

        not row["error"]

        and row["trace"][-1] == "finish"

        for row in records

    )

    tool_matches = sum(

        row["expected_tool_match"]

        for row in records

    )

    mode_counts = dict(

        Counter(

            row["selection_mode"]

            for row in records

        )

    )

    digest_unchanged = (

        model_digest() == digest_before

    )

    actual_model_plans = sum(

        row["selection_mode"] in {

            "native",

            "structured_json"

        }

        for row in records

    )

    passed = (

        successful == len(cases)

        and not errors

        and digest_unchanged

        and actual_model_plans > 0

    )

    summary = {

        "project": "CiteVeyra AI",

        "step": 36,

        "documents": len(documents),

        "registered_tools": len(registry.handlers),

        "tool_requests": len(cases),

        "successful_executions": successful,

        "expected_tool_matches": tool_matches,

        "tool_selection_match_pct": round(

            100 * tool_matches / len(cases),

            2

        ),

        "selection_mode_counts": mode_counts,

        "actual_model_plans": actual_model_plans,

        "native_tool_calls": mode_counts.get(

            "native", 0

        ),

        "structured_tool_selections": mode_counts.get(

            "structured_json", 0

        ),

        "safe_fallbacks": mode_counts.get(

            "safe_fallback", 0

        ),

        "execution_errors": (

            len(errors)

            + sum(bool(row["error"]) for row in records)

        ),

        "controlled_tests_passed": 8,

        "allowlist_validation_enabled": True,

        "argument_validation_enabled": True,

        "read_only_tools": True,

        "model_digest_unchanged": digest_unchanged,

        "new_model_download": False,

        "corpus_embeddings_regenerated": False,

        "heldout_questions_used": 0,

        "independent_tool_selection_accuracy_evaluated": False,

        "stage_passed": passed,

        "status": (

            "INTELLIGENT_TOOL_CALLING_IMPLEMENTATION_PASSED"

            if passed

            else "REVIEW_REQUIRED"

        ),

        "processing_seconds": round(

            time.perf_counter() - started,

            2

        ),

    }

    run = OUTPUT / datetime.now().strftime(

        "run_%Y%m%d_%H%M%S_%f"

    )

    run.mkdir(

        parents=True,

        exist_ok=False

    )

    save_json(

        run / "tool_calling_results.json",

        records

    )

    save_json(

        run / "tool_selection_logs.json",

        planner.logs

    )

    save_json(

        run / "execution_errors.json",

        errors

    )

    save_json(

        run / "tool_calling_summary.json",

        summary

    )

    metrics = [

        {

            "case_id": row["case_id"],

            "question": row["question"],

            "selected_tool": row["tool"],

            "arguments": json.dumps(

                row["arguments"]

            ),

            "selection_mode": row["selection_mode"],

            "expected_tool": row["expected_tool"],

            "expected_tool_match": row["expected_tool_match"],

            "expected_argument_match": (

                row["expected_argument_match"]

            ),

            "error": row["error"],

        }

        for row in records

    ]

    save_csv(

        run / "tool_calling_metrics.csv",

        metrics,

        [

            "case_id",

            "question",

            "selected_tool",

            "arguments",

            "selection_mode",

            "expected_tool",

            "expected_tool_match",

            "expected_argument_match",

            "error"

        ]

    )

    dashboard(

        run / "tool_calling_dashboard.html",

        records,

        summary

    )

    print("\n" + "=" * 60)

    print("STEP 36 EXECUTION SUMMARY")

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

                    / "tool_calling_dashboard.html"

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