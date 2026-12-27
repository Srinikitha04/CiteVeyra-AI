import html
import json
import re
import sqlite3
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path

import numpy as np

from step29_document_summarization import (
    save_json,
    save_csv,
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "conversational_memory"

TOP_K = 5


def require(condition, message):

    if not condition:
        raise ValueError(message)


def followup(question):

    return bool(

        re.search(

            r"\b(it|its|they|their|that|those|them|these|this)\b",

            question,

            re.I

        )

        or re.match(

            r"^(and|what about|how about|also|continue|more)\b",

            question.strip(),

            re.I

        )

    )


class ConversationMemory:

    def __init__(self, path):

        self.db = sqlite3.connect(path)

        self.db.execute("""

            CREATE TABLE IF NOT EXISTS turns (

                session TEXT NOT NULL,

                seq INTEGER NOT NULL,

                question TEXT NOT NULL,

                topic TEXT NOT NULL,

                rewritten TEXT NOT NULL,

                status TEXT NOT NULL,

                evidence TEXT NOT NULL,

                PRIMARY KEY(session, seq)

            )

        """)

        self.db.commit()

    def last(self, session):

        return self.db.execute(

            """

            SELECT question, topic

            FROM turns

            WHERE session = ?

            ORDER BY seq DESC

            LIMIT 1

            """,

            (session,)

        ).fetchone()

    def plan(self, session, question):

        previous = self.last(session)

        if not followup(question):

            return (

                question,

                question,

                "standalone"

            )

        if not previous or not previous[1]:

            return (

                "",

                question,

                "clarification_required"

            )

        prior, topic = previous

        context = topic

        if prior != topic:

            context += (

                " | Previous follow-up: "

                + prior

            )

        rewritten = (

            context

            + " | Follow-up: "

            + question

        )

        return (

            topic,

            rewritten,

            "contextualized"

        )

    def save(

        self,

        session,

        question,

        topic,

        rewritten,

        status,

        evidence

    ):

        with self.db:

            seq = self.db.execute(

                """

                SELECT COALESCE(MAX(seq), 0) + 1

                FROM turns

                WHERE session = ?

                """,

                (session,)

            ).fetchone()[0]

            self.db.execute(

                """

                INSERT INTO turns

                VALUES (?, ?, ?, ?, ?, ?, ?)

                """,

                (

                    session,

                    seq,

                    question,

                    topic,

                    rewritten,

                    status,

                    json.dumps(

                        evidence,

                        ensure_ascii=False

                    )

                )

            )

    def count(self, session):

        return self.db.execute(

            """

            SELECT COUNT(*)

            FROM turns

            WHERE session = ?

            """,

            (session,)

        ).fetchone()[0]

    def reset(self, session):

        with self.db:

            self.db.execute(

                """

                DELETE FROM turns

                WHERE session = ?

                """,

                (session,)

            )

    def close(self):

        self.db.close()


def controlled_tests():

    memory = ConversationMemory(":memory:")

    topic, rewritten, status = memory.plan(

        "A",

        "Explain CSF 2.0"

    )

    assert (

        topic == "Explain CSF 2.0"

        and rewritten == topic

        and status == "standalone"

    )

    print("PASS - standalone_question")

    memory.save(

        "A",

        "Explain CSF 2.0",

        topic,

        rewritten,

        status,

        []

    )

    assert memory.plan(

        "A",

        "What about its functions?"

    )[2] == "contextualized"

    print("PASS - followup_detection")

    assert "CSF 2.0" in memory.plan(

        "A",

        "What about its functions?"

    )[1]

    print("PASS - topic_preserved")

    assert memory.plan(

        "B",

        "What about its functions?"

    )[2] == "clarification_required"

    print("PASS - missing_context_handled")

    topic, rewritten, status = memory.plan(

        "B",

        "Explain SSDF"

    )

    memory.save(

        "B",

        "Explain SSDF",

        topic,

        rewritten,

        status,

        []

    )

    assert "SSDF" in memory.plan(

        "B",

        "What about its functions?"

    )[1]

    print("PASS - second_session_context")

    assert "SSDF" not in memory.plan(

        "A",

        "What about its functions?"

    )[1]

    print("PASS - session_isolation")

    memory.reset("A")

    assert memory.last("A") is None

    print("PASS - session_reset")

    assert memory.last("B") is not None

    print("PASS - reset_preserves_other_sessions")

    memory.close()

    print("\nALL 8 CONTROLLED TESTS PASSED")


class ContextualRetriever:

    def __init__(

        self,

        rows,

        vectors,

        documents,

        model_path

    ):

        from sentence_transformers import (
            SentenceTransformer
        )

        self.rows = rows

        self.vectors = vectors

        self.documents = documents

        self.encoder = SentenceTransformer(

            str(model_path),

            device="cpu",

            local_files_only=True

        )

        self.token_limit = int(

            self.encoder.max_seq_length

        )

        self.eligible = np.asarray(

            [

                len(row["text"].split()) >= 15

                for row in rows

            ],

            dtype=bool

        )

        require(

            bool(self.eligible.any()),

            "No eligible retrieval chunks"

        )

    def token_count(self, query):

        encoded = self.encoder.tokenizer(

            query,

            add_special_tokens=True,

            truncation=False,

            verbose=False

        )

        return len(encoded["input_ids"])

    def fit_query(self, query, topic, question):

        if self.token_count(query) <= self.token_limit:

            return query

        shorter = (

            topic

            + " | Follow-up: "

            + question

        )

        if self.token_count(shorter) <= self.token_limit:

            return shorter

        return None

    def retrieve(self, query):

        require(

            self.token_count(query) <= self.token_limit,

            "Query exceeds model token limit"

        )

        query_vector = self.encoder.encode(

            [query],

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=False

        )[0]

        require(

            len(query_vector)
            == self.vectors.shape[1],

            "Query embedding dimension mismatch"

        )

        require(

            np.all(np.isfinite(query_vector)),

            "Invalid query embedding"

        )

        scores = np.asarray(

            self.vectors @ query_vector,

            dtype=np.float64

        )

        scores[~self.eligible] = -np.inf

        ranking = np.argsort(

            -scores,

            kind="stable"

        )

        evidence = []

        for index in ranking:

            if len(evidence) >= TOP_K:

                break

            index = int(index)

            if not np.isfinite(scores[index]):

                continue

            row = self.rows[index]

            doc_id = row["document_id"]

            document = self.documents[doc_id]

            require(

                int(row["embedding_row"]) == index,

                "Embedding row mismatch"

            )

            require(

                row["source_sha256"].lower()

                == document["sha256"].lower(),

                "Source PDF hash mismatch"

            )

            page = int(row["page_number"])

            require(

                1 <= page <= int(document["page_count"]),

                "Invalid source page"

            )

            evidence.append({

                "rank": len(evidence) + 1,

                "document_id": doc_id,

                "title": row["title"],

                "pdf_page": page,

                "chunk_id": row["chunk_id"],

                "cosine_similarity": round(

                    float(scores[index]),

                    6

                ),

                "quote": row["text"],

                "source_sha256": document["sha256"],

                "pdf_link": (

                    Path(document["path"])

                    .resolve()

                    .as_uri()

                    + f"#page={page}"

                ),

                "exact_chunk_match": True,

            })

        return evidence


def target_rank(evidence, expected_document):

    for item in evidence:

        if item["document_id"] == expected_document:

            return item["rank"]

    return None


def process_turn(

    memory,

    retriever,

    session,

    question,

    expected_document=None

):

    topic, rewritten, status = memory.plan(

        session,

        question

    )

    result = {

        "session_id": session,

        "question": question,

        "remembered_topic": topic,

        "rewritten_query": rewritten,

        "status": status,

        "expected_document": expected_document,

        "standalone_evidence": [],

        "contextual_evidence": [],

        "standalone_target_rank": None,

        "contextual_target_rank": None,

    }

    if status == "clarification_required":

        result["message"] = (

            "Please specify the document or topic "

            "you are referring to."

        )

        memory.save(

            session,

            question,

            topic,

            rewritten,

            status,

            []

        )

        return result

    fitted = retriever.fit_query(

        rewritten,

        topic,

        question

    )

    if fitted is None:

        result["status"] = "input_too_long"

        result["message"] = (

            "Please shorten the question."

        )

        memory.save(

            session,

            question,

            topic,

            rewritten,

            result["status"],

            []

        )

        return result

    result["rewritten_query"] = fitted

    contextual = retriever.retrieve(fitted)

    if fitted == question:

        standalone = contextual

    elif (

        retriever.token_count(question)

        <= retriever.token_limit

    ):

        standalone = retriever.retrieve(question)

    else:

        standalone = []

    result["standalone_evidence"] = standalone

    result["contextual_evidence"] = contextual

    if expected_document:

        result["standalone_target_rank"] = target_rank(

            standalone,

            expected_document

        )

        result["contextual_target_rank"] = target_rank(

            contextual,

            expected_document

        )

    memory.save(

        session,

        question,

        topic,

        fitted,

        status,

        contextual

    )

    return result


def demonstration():

    return [

        {

            "session": "SESSION_A",

            "question": (

                "Explain the NIST Cybersecurity "

                "Framework Version 2.0."

            ),

            "expected_document": "DOC004",

        },

        {

            "session": "SESSION_B",

            "question": (

                "Explain the Secure Software "

                "Development Framework SSDF."

            ),

            "expected_document": "DOC012",

        },

        {

            "session": "SESSION_A",

            "question": (

                "What about its Govern function?"

            ),

            "expected_document": "DOC004",

        },

        {

            "session": "SESSION_B",

            "question": (

                "What about its practices?"

            ),

            "expected_document": "DOC012",

        },

        {

            "session": "SESSION_A",

            "question": (

                "What about its implementation tiers?"

            ),

            "expected_document": "DOC004",

        },

        {

            "session": "SESSION_C",

            "question": (

                "What about its purpose?"

            ),

            "expected_document": None,

        },

    ]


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

<title>CiteVeyra AI | Conversational Memory</title>

<style>

body {
    background: #0b1220;
    color: #e2e8f0;
    font: 16px/1.7 Segoe UI, Arial, sans-serif;
    max-width: 1100px;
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

.question {
    background: #164e63;
    padding: 18px;
    border-radius: 12px;
}

.context {
    background: #1e293b;
    padding: 18px;
    border-radius: 12px;
    margin: 10px 0;
}

.evidence {
    border-left: 4px solid #38bdf8;
    background: #1e293b;
    padding: 18px;
    margin: 15px 0;
}

summary {
    cursor: pointer;
    color: #67e8f9;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

</style>

</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>Intelligent Conversational Memory</h2>

<p>
Persistent session memory and contextual retrieval.
Retrieved evidence is not a generated factual answer.
</p>

"""

    page += (

        '<section>'

        f'<h2>{e(summary["status"])}</h2>'

        f'<p>Sessions: {summary["sessions"]} | '

        f'Turns: {summary["conversation_turns"]} | '

        f'Contextual follow-ups: '

        f'{summary["contextual_followups"]}</p>'

        '</section>'

    )

    for row in records:

        page += (

            '<section>'

            f'<h2>{e(row["session_id"])}</h2>'

            f'<div class="question">'

            f'{e(row["question"])}</div>'

            '<div class="context">'

            f'<b>Remembered topic:</b> '

            f'{e(row["remembered_topic"])}</p>'

            f'<p><b>Rewritten query:</b> '

            f'{e(row["rewritten_query"])}</p>'

            f'<p>Status: {e(row["status"])}</p>'

            '</div>'

        )

        if row.get("message"):

            page += (

                f'<p>{e(row["message"])}</p>'

            )

        if row["expected_document"]:

            page += (

                f'<p>Expected document: '

                f'{e(row["expected_document"])} | '

                f'Standalone rank: '

                f'{e(row["standalone_target_rank"])} | '

                f'Contextual rank: '

                f'{e(row["contextual_target_rank"])}</p>'

            )

        for source in row["contextual_evidence"]:

            page += (

                '<div class="evidence">'

                f'<b>Rank {source["rank"]} | '

                f'{e(source["document_id"])} | '

                f'{e(source["title"])}</b>'

                f'<p>PDF page {source["pdf_page"]} | '

                f'Similarity '

                f'{source["cosine_similarity"]}</p>'

                f'<p>{e(source["quote"])}</p>'

                f'<a href="{e(source["pdf_link"])}">'

                'Open original PDF page</a>'

                '</div>'

            )

        if row["standalone_evidence"]:

            page += (

                '<details>'

                '<summary>Standalone retrieval ranks</summary>'

            )

            for source in row["standalone_evidence"]:

                page += (

                    f'<p>Rank {source["rank"]} | '

                    f'{e(source["document_id"])} | '

                    f'PDF page {source["pdf_page"]}</p>'

                )

            page += '</details>'

        page += '</section>'

    page += (

        '<section>'

        '<h2>Execution Summary</h2>'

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

    print("STEP 32 - CONVERSATIONAL MEMORY")

    print("=" * 60)

    controlled_tests()

    if "--self-test" in sys.argv:

        return

    import step27_multi_document_qa as previous

    print("\nLoading existing validated corpus...")

    (

        rows,

        vectors,

        document_rows,

        model_path,

        tracked

    ) = previous.load_corpus()

    documents = previous.load_documents()

    require(

        len(rows) == len(vectors) == 10442,

        "Unexpected corpus row count"

    )

    require(

        vectors.shape[1] == 384,

        "Embedding dimension mismatch"

    )

    print("\nLoading existing local MiniLM model...")

    retriever = ContextualRetriever(

        rows,

        vectors,

        documents,

        model_path

    )

    run = OUTPUT / datetime.now().strftime(

        "run_%Y%m%d_%H%M%S_%f"

    )

    run.mkdir(

        parents=True,

        exist_ok=False

    )

    database = run / "conversation_memory.sqlite"

    memory = ConversationMemory(database)

    records = []

    for i, case in enumerate(demonstration(), 1):

        print(

            f'\n[{i}/6] {case["session"]}'

        )

        print("Question:", case["question"])

        result = process_turn(

            memory,

            retriever,

            case["session"],

            case["question"],

            case["expected_document"]

        )

        records.append(result)

        print("Status:", result["status"])

        print(

            "Rewritten query:",

            result["rewritten_query"]

        )

        print(

            "Standalone target rank:",

            result["standalone_target_rank"]

        )

        print(

            "Contextual target rank:",

            result["contextual_target_rank"]

        )

        for evidence in result["contextual_evidence"]:

            print(

                f'Rank {evidence["rank"]} | '

                f'{evidence["document_id"]} | '

                f'PDF page {evidence["pdf_page"]}'

            )

    memory.close()

    print("\nReopening persistent SQLite memory...")

    reopened = ConversationMemory(database)

    persistence_verified = (

        reopened.count("SESSION_A") == 3

        and reopened.count("SESSION_B") == 2

        and reopened.count("SESSION_C") == 1

    )

    topic_a = reopened.last("SESSION_A")[1]

    topic_b = reopened.last("SESSION_B")[1]

    isolation_verified = (

        "Cybersecurity Framework"

        in topic_a

        and "SSDF" in topic_b

        and "SSDF" not in topic_a

    )

    reopened.close()

    followups = [

        r for r in records

        if r["status"] == "contextualized"

    ]

    clarifications = sum(

        r["status"] == "clarification_required"

        for r in records

    )

    standalone_hits = sum(

        r["standalone_target_rank"] is not None

        for r in followups

    )

    contextual_hits = sum(

        r["contextual_target_rank"] is not None

        for r in followups

    )

    improved = 0
    worsened = 0

    for row in followups:

        old = (

            row["standalone_target_rank"]

            or TOP_K + 1

        )

        new = (

            row["contextual_target_rank"]

            or TOP_K + 1

        )

        if new < old:

            improved += 1

        elif new > old:

            worsened += 1

    evidence_count = sum(

        len(r["contextual_evidence"])

        for r in records

    )

    passed = (

        persistence_verified

        and isolation_verified

        and len(followups) == 3

        and clarifications == 1

        and all(

            len(r["contextual_evidence"]) == TOP_K

            for r in records

            if r["status"]

            in ("standalone", "contextualized")

        )

    )

    summary = {

        "project": "CiteVeyra AI",

        "step": 32,

        "documents": len(documents),

        "indexed_chunks": len(rows),

        "sessions": 3,

        "conversation_turns": len(records),

        "standalone_turns": sum(

            r["status"] == "standalone"

            for r in records

        ),

        "contextual_followups": len(followups),

        "clarification_requests": clarifications,

        "contextual_evidence_records": evidence_count,

        "top_k": TOP_K,

        "standalone_followup_target_hits": standalone_hits,

        "contextual_followup_target_hits": contextual_hits,

        "followup_rank_improvements": improved,

        "followup_rank_worsenings": worsened,

        "sqlite_persistence_verified": persistence_verified,

        "session_isolation_verified": isolation_verified,

        "controlled_tests_passed": 8,

        "silent_token_truncation": False,

        "new_model_download": False,

        "corpus_embeddings_regenerated": False,

        "llm_answer_generation": False,

        "heldout_questions_used": 0,

        "independent_retrieval_accuracy_evaluated": False,

        "stage_passed": passed,

        "status": (

            "CONVERSATIONAL_MEMORY_IMPLEMENTATION_PASSED"

            if passed

            else "REVIEW_REQUIRED"

        ),

        "processing_seconds": round(

            time.perf_counter() - started,

            2

        ),

    }

    save_json(

        run / "conversation_transcripts.json",

        records

    )

    save_json(

        run / "memory_summary.json",

        summary

    )

    metrics = [

        {

            "session_id": r["session_id"],

            "question": r["question"],

            "remembered_topic": r["remembered_topic"],

            "rewritten_query": r["rewritten_query"],

            "status": r["status"],

            "expected_document": r["expected_document"],

            "standalone_target_rank": (

                r["standalone_target_rank"]

            ),

            "contextual_target_rank": (

                r["contextual_target_rank"]

            ),

        }

        for r in records

    ]

    save_csv(

        run / "conversation_metrics.csv",

        metrics,

        [

            "session_id",

            "question",

            "remembered_topic",

            "rewritten_query",

            "status",

            "expected_document",

            "standalone_target_rank",

            "contextual_target_rank"

        ]

    )

    create_dashboard(

        run / "conversational_memory_dashboard.html",

        records,

        summary

    )

    print("\n" + "=" * 60)

    print("STEP 32 EXECUTION SUMMARY")

    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nOutputs saved:", run)

    if sys.platform == "win32":

        try:

            webbrowser.open(

                (

                    run

                    / "conversational_memory_dashboard.html"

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