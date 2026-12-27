import csv
import html
import json
import re
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "document_summarization"
LIMIT = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sentences(text):

    cuts = [0] + [
        m.end()
        for m in re.finditer(
            r'(?<=[.!?])\s+(?=[A-Z0-9"“(])',
            text
        )
    ] + [len(text)]

    result = []

    for a, b in zip(cuts, cuts[1:]):

        while a < b and text[a].isspace():
            a += 1

        while b > a and text[b - 1].isspace():
            b -= 1

        quote = text[a:b]
        words = len(quote.split())

        if not 15 <= words <= 75:
            continue

        if not re.match(r'^[A-Z"“(]', quote):
            continue

        if not quote.endswith((".", "!", "?")):
            continue

        if "http://" in quote or "https://" in quote:
            continue

        result.append((a, b, quote, words))

    return result


def normalized(matrix):

    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)

    require(
        np.all(np.isfinite(matrix)) and np.all(norms > 0),
        "Invalid embedding vectors"
    )

    return matrix / norms[:, None]


def select_candidates(candidates, vectors, limit=LIMIT):

    if not candidates:
        return []

    unit = normalized(vectors)

    center = unit.mean(axis=0)
    norm = np.linalg.norm(center)

    centrality = (
        unit @ (center / norm)
        if norm > 0
        else np.zeros(len(unit))
    )

    pages = [c["pdf_page"] for c in candidates]

    lo, hi = min(pages), max(pages)

    bands = [
        min(3, (p - lo) * 4 // (hi - lo + 1))
        for p in pages
    ]

    chosen = []
    used_pages = set()
    used_text = set()

    def choose(pool):

        allowed = [
            i for i in pool
            if pages[i] not in used_pages
            and candidates[i]["quote"].casefold()
            not in used_text
        ]

        if not allowed or len(chosen) >= limit:
            return

        def score(i):

            similarity = max(
                [
                    float(unit[i] @ unit[j])
                    for j in chosen
                ],
                default=0.0
            )

            return (
                float(centrality[i])
                - 0.45 * max(0.0, similarity)
            )

        j = max(
            allowed,
            key=lambda i: (
                score(i),
                -pages[i],
                -i
            )
        )

        chosen.append(j)
        used_pages.add(pages[j])

        used_text.add(
            candidates[j]["quote"].casefold()
        )

    for band in sorted(set(bands)):

        choose([
            i for i, b in enumerate(bands)
            if b == band
        ])

    while len(chosen) < limit:

        before = len(chosen)

        choose(range(len(candidates)))

        if before == len(chosen):
            break

    return [
        candidates[i]
        for i in sorted(
            chosen,
            key=lambda i: pages[i]
        )
    ]


def self_test():

    phrase = (
        "This document describes a relevant security process "
        "and explains how an organization manages risk "
        "across its information systems."
    )

    text = "  " + phrase + "  "

    spans = sentences(text)

    assert len(spans) == 1

    print("PASS - sentence_extraction")

    a, b, q, _ = spans[0]

    assert text[a:b] == q == phrase

    print("PASS - exact_source_offsets")

    assert not sentences(
        "Incomplete short fragment"
    )

    print("PASS - short_fragment_rejected")

    assert not sentences(phrase.rstrip("."))

    print("PASS - incomplete_sentence_rejected")

    candidates = [
        {
            "pdf_page": i + 1,
            "quote": phrase + str(i)
        }
        for i in range(8)
    ]

    selected = select_candidates(
        candidates, np.eye(8), 4
    )

    assert [
        c["pdf_page"] for c in selected
    ] == [1, 3, 5, 7]

    print("PASS - page_band_diversity")

    assert len(
        select_candidates(
            candidates, np.eye(8), 2
        )
    ) == 2

    print("PASS - summary_size_limit")

    dup = [
        {"pdf_page": 1, "quote": phrase},
        {"pdf_page": 1, "quote": phrase}
    ]

    assert len(
        select_candidates(dup, np.eye(2))
    ) == 1

    print("PASS - duplicate_rejected")

    assert not select_candidates([], [])

    print("PASS - empty_input_handled")

    print("\nALL 8 CONTROLLED TESTS PASSED")

    return True


def summarize(
    doc_id,
    document,
    rows,
    vectors,
    indices
):

    candidates = []
    pages = set()

    for index in indices:

        index = int(index)
        row = rows[index]

        require(
            row["document_id"] == doc_id,
            "Document row mismatch"
        )

        require(
            int(row["embedding_row"]) == index,
            "Embedding row mismatch"
        )

        require(
            row["source_sha256"].lower()
            == document["sha256"].lower(),
            "Source hash mismatch"
        )

        page = int(row["page_number"])

        require(
            1 <= page <= int(document["page_count"]),
            "Invalid PDF page"
        )

        pages.add(page)

        spans = sentences(row["text"])

        if not spans:
            continue

        a, b, quote, words = min(
            spans,
            key=lambda s: abs(s[3] - 35)
        )

        candidates.append({

            "document_id": doc_id,

            "title": row["title"],

            "pdf_page": page,

            "chunk_id": row["chunk_id"],

            "embedding_row": index,

            "start_char": a,

            "end_char_exclusive": b,

            "quote": quote,

            "words": words,

            "source_url": row.get(
                "source_url", ""
            ),

            "source_sha256": document["sha256"],

            "pdf_link": (
                Path(document["path"])
                .resolve()
                .as_uri()
                + f"#page={page}"
            ),

        })

    require(
        candidates,
        "No eligible complete-sentence candidates"
    )

    selected = select_candidates(

        candidates,

        vectors[
            [
                c["embedding_row"]
                for c in candidates
            ]
        ]

    )

    require(
        selected,
        "No summary excerpts"
    )

    for rank, c in enumerate(selected, 1):

        row = rows[c["embedding_row"]]

        require(

            row["text"][
                c["start_char"]:
                c["end_char_exclusive"]
            ] == c["quote"],

            "Exact quotation mismatch"

        )

        c["citation_id"] = (
            f"{doc_id}_S{rank:02d}"
        )

        c["exact_chunk_match"] = True

    return {

        "document_id": doc_id,

        "title": selected[0]["title"],

        "pdf_pages": int(
            document["page_count"]
        ),

        "indexed_pages": len(pages),

        "indexed_chunks": len(indices),

        "eligible_sentence_candidates": len(
            candidates
        ),

        "summary_excerpts": len(selected),

        "summary_words": sum(
            c["words"] for c in selected
        ),

        "cited_pages": len({
            c["pdf_page"] for c in selected
        }),

        "citations": selected,

        "status": "completed",

    }


def save_json(path, data):

    path.write_text(

        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"

    )


def save_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        writer = csv.DictWriter(

            handle,

            fieldnames=fields,

            extrasaction="ignore"

        )

        writer.writeheader()
        writer.writerows(rows)


def dashboard(path, records, summary):

    def e(value):

        return html.escape(
            str(value),
            quote=True
        )

    sections = []

    for row in records:

        items = []

        for c in row.get("citations", []):

            items.append(

                f'<li>{e(c["quote"])} '

                f'<a href="{e(c["pdf_link"])}">'

                f'{e(c["citation_id"])} · '

                f'PDF page {c["pdf_page"]}'

                '</a></li>'

            )

        sections.append(

            f'<section>'

            f'<h2>{e(row["document_id"])} · '

            f'{e(row.get("title", ""))}</h2>'

            f'<p>{e(row["status"])} | '

            f'PDF pages: '

            f'{e(row.get("pdf_pages", "—"))} | '

            f'Cited pages: '

            f'{e(row.get("cited_pages", "—"))}</p>'

            f'<p>{e(row.get("error", ""))}</p>'

            f'<ol>{"".join(items)}</ol>'

            '</section>'

        )

    page = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport"
content="width=device-width,initial-scale=1">

<title>CiteVeyra AI | Document Summarization</title>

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

li {
    margin: 15px 0;
}

a {
    display: inline-block;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

</style>
</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>Intelligent Document Summarization</h2>

<p>
Extractive summaries with exact chunk quotations
and PDF page links.
Coverage and semantic completeness have not
been independently evaluated.
</p>

"""

    page += (

        '<section>'

        f'<h2>{e(summary["status"])}</h2>'

        f'<p>Documents summarized: '

        f'{summary["summarized_documents"]}'

        f' / {summary["documents"]}'

        f' | Excerpts: {summary["verified_quotes"]}</p>'

        '</section>'

    )

    page += "".join(sections)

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

    print("STEP 29 - DOCUMENT SUMMARIZATION")

    print("=" * 60)

    self_test()

    if "--self-test" in sys.argv:
        return

    import step27_multi_document_qa as previous

    print("\nVerifying existing native-text corpus...")

    (
        rows,
        vectors,
        document_rows,
        model_path,
        tracked
    ) = previous.load_corpus()

    documents = previous.load_documents()

    require(
        len(documents) == 15,
        "Expected 15 validated documents"
    )

    require(
        set(document_rows) == set(documents),
        "Corpus document mismatch"
    )

    require(
        len(rows) == len(vectors) == 10442,
        "Unexpected vector rows"
    )

    require(
        vectors.shape[1] == 384,
        "Unexpected embedding dimensions"
    )

    print("Documents:", len(documents))
    print("Indexed chunks:", len(rows))
    print("Embedding dimension:", vectors.shape[1])

    print("\nGenerating extractive document summaries...")

    run = OUTPUT / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    run.mkdir(
        parents=True,
        exist_ok=False
    )

    records = []

    for doc_id in sorted(documents):

        try:

            result = summarize(

                doc_id,

                documents[doc_id],

                rows,

                vectors,

                document_rows[doc_id]

            )

            print(

                f'{doc_id} | '

                f'{result["summary_excerpts"]} excerpts | '

                f'{result["summary_words"]} words'

            )

        except Exception as exc:

            result = {

                "document_id": doc_id,

                "status": "review_required",

                "error": str(exc),

                "citations": []

            }

            print(
                doc_id,
                "| REVIEW REQUIRED |",
                exc
            )

        records.append(result)

    citations = [

        c

        for r in records

        for c in r["citations"]

    ]

    completed = sum(

        r["status"] == "completed"

        for r in records

    )

    verified = sum(

        c["exact_chunk_match"]

        for c in citations

    )

    print("\nRechecking original PDF hashes...")

    rechecked = previous.load_documents()

    preserved = (

        set(rechecked) == set(documents)

        and all(

            rechecked[d]["sha256"]
            == documents[d]["sha256"]

            for d in documents

        )

    )

    passed = (

        completed == len(documents)

        and verified == len(citations)

        and preserved

    )

    summary = {

        "project": "CiteVeyra AI",

        "step": 29,

        "documents": len(documents),

        "pdf_pages": sum(

            int(d["page_count"])

            for d in documents.values()

        ),

        "indexed_chunks": len(rows),

        "embedding_dimension": int(
            vectors.shape[1]
        ),

        "summarized_documents": completed,

        "verified_quotes": verified,

        "summary_words": sum(

            c["words"] for c in citations

        ),

        "max_excerpts_per_document": LIMIT,

        "failed_documents": (

            len(documents) - completed

        ),

        "method": (

            "Existing embedding centroid, "

            "page-band diversity, MMR, "

            "exact sentence extraction"

        ),

        "controlled_tests_passed": 8,

        "new_model_download": False,

        "new_embedding_generation": False,

        "llm_generation": False,

        "pdf_hashes_reverified": preserved,

        "original_pdfs_modified": False,

        "heldout_questions_used": 0,

        "exact_chunk_quote_validation": True,

        "independent_summary_quality_evaluated": False,

        "stage_passed": passed,

        "status": (

            "DOCUMENT_SUMMARIZATION_IMPLEMENTATION_PASSED"

            if passed

            else "REVIEW_REQUIRED"

        ),

        "processing_seconds": round(

            time.perf_counter() - started,

            2

        ),

    }

    with (
        run / "document_summaries.jsonl"
    ).open(
        "w",
        encoding="utf-8"
    ) as handle:

        for r in records:

            handle.write(

                json.dumps(
                    r,
                    ensure_ascii=False
                )

                + "\n"

            )

    save_csv(

        run / "document_summary_metrics.csv",

        records,

        [

            "document_id",

            "title",

            "pdf_pages",

            "indexed_pages",

            "indexed_chunks",

            "eligible_sentence_candidates",

            "summary_excerpts",

            "summary_words",

            "cited_pages",

            "status",

            "error"

        ]

    )

    save_csv(

        run / "summary_citations.csv",

        citations,

        [

            "citation_id",

            "document_id",

            "title",

            "pdf_page",

            "chunk_id",

            "embedding_row",

            "start_char",

            "end_char_exclusive",

            "quote",

            "words",

            "source_url",

            "source_sha256",

            "pdf_link",

            "exact_chunk_match"

        ]

    )

    save_json(

        run / "document_summarization_summary.json",

        summary

    )

    dashboard(

        run / "document_summarization_dashboard.html",

        records,

        summary

    )

    print("\n" + "=" * 60)

    print("STEP 29 EXECUTION SUMMARY")

    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nOutputs saved:", run)

    if sys.platform == "win32":

        try:

            webbrowser.open(

                (
                    run
                    / "document_summarization_dashboard.html"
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