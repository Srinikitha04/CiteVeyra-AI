import difflib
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

OUTPUT = ROOT / "outputs" / "document_version_comparison"

OLD_ID = "DOC003"
NEW_ID = "DOC004"

THRESHOLD = 0.60
MIN_WORDS = 35


def require(condition, message):

    if not condition:
        raise ValueError(message)


def tokens(text):

    return re.findall(r"\S+", text)


def normalize(text):

    return " ".join(tokens(text)).casefold()


def unit(matrix):

    matrix = np.asarray(
        matrix,
        dtype=np.float32
    )

    norms = np.linalg.norm(
        matrix,
        axis=1
    )

    require(

        np.all(np.isfinite(matrix))
        and np.all(norms > 0),

        "Invalid embedding vectors"

    )

    return matrix / norms[:, None]


def nearest(old, new, batch=128):

    a = unit(old)
    b = unit(new)

    forward = []

    for start in range(0, len(a), batch):

        score = a[start:start + batch] @ b.T

        ids = score.argmax(axis=1)

        forward.extend(

            (
                int(j),
                float(score[i, j])
            )

            for i, j in enumerate(ids)

        )

    reverse = []

    for start in range(0, len(b), batch):

        score = b[start:start + batch] @ a.T

        ids = score.argmax(axis=1)

        reverse.extend(
            int(j) for j in ids
        )

    return forward, reverse


def matching(forward, reverse, threshold):

    return [

        (i, j, score)

        for i, (j, score) in enumerate(forward)

        if score >= threshold
        and reverse[j] == i

    ]


def word_diff(a, b):

    x = tokens(a)
    y = tokens(b)

    matcher = difflib.SequenceMatcher(

        None,

        x,

        y,

        autojunk=False

    )

    operations = []

    for tag, i, j, k, l in matcher.get_opcodes():

        if tag != "equal":

            operations.append({

                "operation": tag,

                "old_text": " ".join(x[i:j]),

                "new_text": " ".join(y[k:l]),

            })

    return float(matcher.ratio()), operations


def controlled_tests():

    a = np.eye(3, dtype=np.float32)
    b = a[[2, 0, 1]]

    forward, reverse = nearest(a, b, 2)

    assert [

        (i, j)

        for i, j, score in matching(
            forward, reverse, 0.60
        )

    ] == [(0, 1), (1, 2), (2, 0)]

    print("PASS - correct_semantic_pair_matching")

    assert not matching(
        [(0, 0.20)], [0], 0.60
    )

    print("PASS - low_similarity_rejected")

    assert len(

        matching(
            [(0, 0.90), (0, 0.80)],
            [0],
            0.60
        )

    ) == 1

    print("PASS - mutual_matching")

    assert normalize(
        "Example   TEXT"
    ) == "example text"

    print("PASS - duplicate_normalization")

    ratio, operations = word_diff(
        "old policy",
        "new policy"
    )

    assert (

        ratio == 0.5

        and operations[0]["operation"]
        == "replace"

    )

    print("PASS - replacement_detection")

    assert word_diff(

        "same text",

        "same text"

    ) == (1.0, [])

    print("PASS - unchanged_text_detection")

    assert word_diff(

        "a b",

        "a b c"

    )[1][0]["operation"] == "insert"

    print("PASS - insertion_detection")

    assert word_diff(

        "a b c",

        "a b"

    )[1][0]["operation"] == "delete"

    print("PASS - deletion_detection")

    print("\nALL 8 CONTROLLED TESTS PASSED")

    return True


def prepare_document(
    doc_id,
    document,
    rows,
    indices
):

    candidates = []

    seen = set()

    short_excluded = 0
    duplicates_excluded = 0

    for index in indices:

        index = int(index)

        row = rows[index]

        require(

            row["document_id"] == doc_id,

            "Document identity mismatch"

        )

        require(

            int(row["embedding_row"]) == index,

            "Embedding row mismatch"

        )

        require(

            row["source_sha256"].lower()
            == document["sha256"].lower(),

            "Document hash mismatch"

        )

        text = row["text"]

        page = int(row["page_number"])

        require(

            1 <= page <= int(document["page_count"]),

            "Invalid PDF page"

        )

        if len(tokens(text)) < MIN_WORDS:

            short_excluded += 1

            continue

        key = normalize(text)

        if key in seen:

            duplicates_excluded += 1

            continue

        seen.add(key)

        candidates.append({

            "document_id": doc_id,

            "title": row["title"],

            "chunk_id": row["chunk_id"],

            "embedding_row": index,

            "pdf_page": page,

            "text": text,

            "words": len(tokens(text)),

            "source_sha256": document["sha256"],

            "source_url": row.get(
                "source_url", ""
            ),

            "pdf_link": (

                Path(document["path"])
                .resolve()
                .as_uri()

                + f"#page={page}"

            ),

        })

    return candidates, {

        "document_id": doc_id,

        "indexed_chunks": len(indices),

        "eligible_unique_chunks": len(candidates),

        "short_chunks_excluded": short_excluded,

        "duplicate_chunks_excluded": (
            duplicates_excluded
        ),

    }


def validate_source(candidate, rows):

    row = rows[candidate["embedding_row"]]

    require(

        row["document_id"]
        == candidate["document_id"],

        "Source document mismatch"

    )

    require(

        row["chunk_id"] == candidate["chunk_id"],

        "Source chunk mismatch"

    )

    require(

        int(row["page_number"])
        == candidate["pdf_page"],

        "Source page mismatch"

    )

    require(

        row["text"] == candidate["text"],

        "Exact source text mismatch"

    )

    return True


def compare_documents(old, new, vectors, rows):

    old_vectors = vectors[

        [
            c["embedding_row"]
            for c in old
        ]

    ]

    new_vectors = vectors[

        [
            c["embedding_row"]
            for c in new
        ]

    ]

    forward, reverse = nearest(
        old_vectors,
        new_vectors
    )

    matches = matching(
        forward,
        reverse,
        THRESHOLD
    )

    old_used = set()
    new_used = set()

    pairs = []

    for index, (i, j, score) in enumerate(
        matches, 1
    ):

        a = old[i]
        b = new[j]

        old_used.add(i)
        new_used.add(j)

        require(

            validate_source(a, rows)
            and validate_source(b, rows),

            "Source verification failed"

        )

        lexical_ratio, changes = word_diff(

            a["text"],

            b["text"]

        )

        if not changes:

            category = "same_word_sequence"

        else:

            category = "different_word_sequence"

        pairs.append({

            "pair_id": f"PAIR{index:04d}",

            "cosine_similarity": round(
                score, 6
            ),

            "lexical_similarity": round(
                lexical_ratio, 6
            ),

            "category": category,

            "old_source": a,

            "new_source": b,

            "difference_operations": changes,

            "source_verified": True,

        })

    unmatched = []

    for i, candidate in enumerate(old):

        if i in old_used:
            continue

        j, score = forward[i]

        unmatched.append({

            "document_id": OLD_ID,

            "chunk_id": candidate["chunk_id"],

            "pdf_page": candidate["pdf_page"],

            "text": candidate["text"],

            "nearest_chunk": new[j]["chunk_id"],

            "nearest_similarity": round(
                score, 6
            ),

            "reason": (

                "below_similarity_threshold"

                if score < THRESHOLD

                else "not_mutual_nearest_neighbor"

            ),

            "classification": (
                "unmatched_old_candidate"
            ),

        })

    old_unit = unit(old_vectors)
    new_unit = unit(new_vectors)

    for j, candidate in enumerate(new):

        if j in new_used:
            continue

        i = reverse[j]

        score = float(
            new_unit[j] @ old_unit[i]
        )

        unmatched.append({

            "document_id": NEW_ID,

            "chunk_id": candidate["chunk_id"],

            "pdf_page": candidate["pdf_page"],

            "text": candidate["text"],

            "nearest_chunk": old[i]["chunk_id"],

            "nearest_similarity": round(
                score, 6
            ),

            "reason": (

                "below_similarity_threshold"

                if score < THRESHOLD

                else "not_mutual_nearest_neighbor"

            ),

            "classification": (
                "unmatched_new_candidate"
            ),

        })

    return pairs, unmatched


def save_json(path, data):

    path.write_text(

        json.dumps(

            data,

            indent=2,

            ensure_ascii=False

        ),

        encoding="utf-8"

    )


def create_dashboard(path, pairs, summary):

    def e(value):

        return html.escape(
            str(value),
            quote=True
        )

    pair_sections = []

    ordered = sorted(

        pairs,

        key=lambda p: (

            -p["cosine_similarity"],

            p["pair_id"]

        )

    )

    for pair in ordered:

        old = pair["old_source"]

        new = pair["new_source"]

        differences = []

        for op in pair["difference_operations"]:

            differences.append(

                '<div class="diff">'

                f'<b>{e(op["operation"])}</b>'

                f'<p class="old">'

                f'{e(op["old_text"])}</p>'

                f'<p class="new">'

                f'{e(op["new_text"])}</p>'

                '</div>'

            )

        if not differences:

            differences.append(

                "<p>Same word sequence.</p>"

            )

        pair_sections.append(

            f'<section>'

            f'<h2>{e(pair["pair_id"])}</h2>'

            f'<p>Semantic similarity: '

            f'{pair["cosine_similarity"]:.4f} | '

            f'Lexical similarity: '

            f'{pair["lexical_similarity"]:.4f}</p>'

            '<div class="comparison">'

            '<div class="source">'

            '<h3>2018 Framework</h3>'

            f'<p>{e(old["text"])}</p>'

            f'<a href="{e(old["pdf_link"])}">'

            f'Open DOC003 · PDF page '

            f'{old["pdf_page"]}</a>'

            '</div>'

            '<div class="source">'

            '<h3>2024 Framework</h3>'

            f'<p>{e(new["text"])}</p>'

            f'<a href="{e(new["pdf_link"])}">'

            f'Open DOC004 · PDF page '

            f'{new["pdf_page"]}</a>'

            '</div>'

            '</div>'

            '<details>'

            '<summary>Word-level differences</summary>'

            + "".join(differences)

            + '</details></section>'

        )

    page = """<!doctype html>
<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
content="width=device-width,initial-scale=1">

<title>CiteVeyra AI | Document Version Comparison</title>

<style>

body {
    background: #0b1220;
    color: #e2e8f0;
    font: 16px/1.7 Segoe UI, Arial, sans-serif;
    max-width: 1350px;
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

.comparison {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
}

.source {
    background: #1e293b;
    border-radius: 10px;
    padding: 18px;
}

.diff {
    background: #0f172a;
    margin: 15px 0;
    padding: 15px;
    border-radius: 8px;
}

.old {
    background: #450a0a;
    color: #fecaca;
    padding: 10px;
}

.new {
    background: #052e16;
    color: #bbf7d0;
    padding: 10px;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

summary {
    cursor: pointer;
    color: #67e8f9;
    margin-top: 18px;
}

@media(max-width: 800px) {
    .comparison {
        grid-template-columns: 1fr;
    }
}

</style>

</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>Intelligent Document Version Comparison</h2>

<p>2018 CSF 1.1 versus 2024 CSF 2.0</p>

<p>
Semantic matching and word-level differences
are candidate alignments, not validated
policy changes.
</p>

"""

    page += (

        '<section>'

        f'<h2>{e(summary["status"])}</h2>'

        f'<p>Aligned passage candidates: '

        f'{summary["aligned_pairs"]}</p>'

        f'<p>Different word sequences: '

        f'{summary["different_word_sequence_pairs"]}</p>'

        f'<p>Unmatched older candidates: '

        f'{summary["unmatched_old_candidates"]}</p>'

        f'<p>Unmatched newer candidates: '

        f'{summary["unmatched_new_candidates"]}</p>'

        '<p>Unmatched candidates do not establish '

        'document-wide additions or deletions.</p>'

        '<a href="version_comparison_metrics.csv">'

        'Comparison metrics</a> | '

        '<a href="unmatched_passages.csv">'

        'Unmatched candidates</a>'

        '</section>'

    )

    page += "".join(pair_sections)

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

    print("STEP 30 - DOCUMENT VERSION COMPARISON")

    print("=" * 60)

    controlled_tests()

    if "--self-test" in sys.argv:

        return

    import step27_multi_document_qa as previous

    from step29_document_summarization import save_csv

    print("\nVerifying existing corpus...")

    (
        rows,
        vectors,
        document_rows,
        model_path,
        tracked
    ) = previous.load_corpus()

    documents = previous.load_documents()

    require(

        OLD_ID in documents

        and NEW_ID in documents,

        "Required document versions missing"

    )

    require(

        len(rows) == len(vectors) == 10442,

        "Unexpected corpus row count"

    )

    old, old_metrics = prepare_document(

        OLD_ID,

        documents[OLD_ID],

        rows,

        document_rows[OLD_ID]

    )

    new, new_metrics = prepare_document(

        NEW_ID,

        documents[NEW_ID],

        rows,

        document_rows[NEW_ID]

    )

    require(old and new, "No eligible passages")

    require(

        "1.1" in old[0]["title"]

        and "2.0" in new[0]["title"],

        "Document version identity mismatch"

    )

    print("\nOlder version:", old[0]["title"])

    print("Eligible chunks:", len(old))

    print("\nNewer version:", new[0]["title"])

    print("Eligible chunks:", len(new))

    print("\nComputing semantic alignment...")

    pairs, unmatched = compare_documents(

        old,

        new,

        vectors,

        rows

    )

    print("Aligned pairs:", len(pairs))

    print("Unmatched candidates:", len(unmatched))

    print("\nRechecking original PDFs...")

    rechecked = previous.load_documents()

    preserved = all(

        rechecked[d]["sha256"]

        == documents[d]["sha256"]

        for d in (OLD_ID, NEW_ID)

    )

    same_pairs = sum(

        p["category"] == "same_word_sequence"

        for p in pairs

    )

    different_pairs = len(pairs) - same_pairs

    unmatched_old = sum(

        row["document_id"] == OLD_ID

        for row in unmatched

    )

    unmatched_new = sum(

        row["document_id"] == NEW_ID

        for row in unmatched

    )

    accounting_verified = (

        len(pairs) + unmatched_old == len(old)

        and len(pairs) + unmatched_new == len(new)

    )

    verified_pairs = sum(

        p["source_verified"]

        for p in pairs

    )

    passed = (

        bool(pairs)

        and verified_pairs == len(pairs)

        and accounting_verified

        and preserved

    )

    summary = {

        "project": "CiteVeyra AI",

        "step": 30,

        "old_document": OLD_ID,

        "new_document": NEW_ID,

        "old_title": old[0]["title"],

        "new_title": new[0]["title"],

        "old_pdf_pages": int(
            documents[OLD_ID]["page_count"]
        ),

        "new_pdf_pages": int(
            documents[NEW_ID]["page_count"]
        ),

        "old_document_metrics": old_metrics,

        "new_document_metrics": new_metrics,

        "similarity_threshold": THRESHOLD,

        "minimum_chunk_words": MIN_WORDS,

        "candidate_similarity_pairs": (

            len(old) * len(new)

        ),

        "aligned_pairs": len(pairs),

        "verified_source_pairs": verified_pairs,

        "same_word_sequence_pairs": same_pairs,

        "different_word_sequence_pairs": different_pairs,

        "unmatched_old_candidates": unmatched_old,

        "unmatched_new_candidates": unmatched_new,

        "old_alignment_pct": round(

            100 * len(pairs) / len(old),

            2

        ),

        "new_alignment_pct": round(

            100 * len(pairs) / len(new),

            2

        ),

        "mean_aligned_cosine_similarity": (

            round(

                sum(

                    p["cosine_similarity"]

                    for p in pairs

                ) / len(pairs),

                6

            )

            if pairs else None

        ),

        "accounting_verified": accounting_verified,

        "pdf_hashes_reverified": preserved,

        "original_pdfs_modified": False,

        "new_embedding_generation": False,

        "new_model_download": False,

        "heldout_questions_used": 0,

        "controlled_tests_passed": 8,

        "semantic_change_accuracy_evaluated": False,

        "document_wide_additions_verified": False,

        "document_wide_deletions_verified": False,

        "stage_passed": passed,

        "status": (

            "VERSION_COMPARISON_IMPLEMENTATION_PASSED"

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

    with (
        run / "version_comparison_results.jsonl"
    ).open(
        "w",
        encoding="utf-8"
    ) as handle:

        for pair in pairs:

            handle.write(

                json.dumps(
                    pair,
                    ensure_ascii=False
                )

                + "\n"

            )

    metrics = []

    for pair in pairs:

        metrics.append({

            "pair_id": pair["pair_id"],

            "old_chunk_id": (
                pair["old_source"]["chunk_id"]
            ),

            "old_pdf_page": (
                pair["old_source"]["pdf_page"]
            ),

            "new_chunk_id": (
                pair["new_source"]["chunk_id"]
            ),

            "new_pdf_page": (
                pair["new_source"]["pdf_page"]
            ),

            "cosine_similarity": (
                pair["cosine_similarity"]
            ),

            "lexical_similarity": (
                pair["lexical_similarity"]
            ),

            "category": pair["category"],

            "difference_operations": len(

                pair["difference_operations"]

            ),

            "source_verified": (
                pair["source_verified"]
            ),

        })

    save_csv(

        run / "version_comparison_metrics.csv",

        metrics,

        [

            "pair_id",

            "old_chunk_id",

            "old_pdf_page",

            "new_chunk_id",

            "new_pdf_page",

            "cosine_similarity",

            "lexical_similarity",

            "category",

            "difference_operations",

            "source_verified"

        ]

    )

    save_csv(

        run / "unmatched_passages.csv",

        unmatched,

        [

            "document_id",

            "chunk_id",

            "pdf_page",

            "text",

            "nearest_chunk",

            "nearest_similarity",

            "reason",

            "classification"

        ]

    )

    save_csv(

        run / "document_version_metrics.csv",

        [old_metrics, new_metrics],

        [

            "document_id",

            "indexed_chunks",

            "eligible_unique_chunks",

            "short_chunks_excluded",

            "duplicate_chunks_excluded"

        ]

    )

    save_json(

        run / "version_comparison_summary.json",

        summary

    )

    create_dashboard(

        run / "version_comparison_dashboard.html",

        pairs,

        summary

    )

    print("\n" + "=" * 60)

    print("STEP 30 EXECUTION SUMMARY")

    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nOutputs saved:", run)

    if sys.platform == "win32":

        try:

            webbrowser.open(

                (

                    run

                    / "version_comparison_dashboard.html"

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