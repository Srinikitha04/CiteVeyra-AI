import argparse
import csv
import html
import json
import re
import sys
import time

from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import step11_fixed_size_chunking as fixed


ROOT = Path(__file__).resolve().parents[1]

BASELINE = (
    ROOT
    / "outputs"
    / "fixed_size_chunking"
    / "run_20261224_174433_400959"
)

SIZE = 200
OVERLAP = 40

STRATEGIES = {
    "recursive_words": (
        "segment",
        "sentence",
        "line",
    ),
    "structure_aware_words": (
        "heading",
        "segment",
        "sentence",
        "line",
    ),
}

require = fixed.require

META = (
    "document_id",
    "page_id",
    "page_number",
    "printed_page_label",
    "title",
    "source_url",
    "source_sha256",
    "native_text_sha256",
)


# ============================================================
# HEADING DETECTION
# ============================================================

def heading_like(text):

    words = text.split()

    if not 1 <= len(words) <= 12:
        return False

    if text.endswith((".", "?", "!", ";")):
        return False

    return bool(
        re.match(
            r"^(?:\d{1,2}(?:\.\d+)*\s+|"
            r"(?:Appendix|Chapter|Section)\s+)[A-Z0-9]",
            text,
        )
        or (
            len(words) >= 2
            and text.isupper()
            and sum(ch.isalpha() for ch in text) >= 5
        )
    )


# ============================================================
# DOCUMENT BOUNDARY EXTRACTION
# ============================================================

def boundaries(records):

    marks = {
        k: []
        for k in (
            "heading",
            "segment",
            "sentence",
            "line",
        )
    }

    n = len(records)

    abbreviations = {
        "e.g.", "i.e.", "etc.", "fig.",
        "no.", "dr.", "mr.", "ms.", "vs.",
    }

    for i in range(1, n):

        previous = records[i - 1]
        current = records[i]

        if current[1] != previous[1]:
            marks["segment"].append(i)

        if current[3] != previous[3]:

            marks["line"].append(i)

            j = i + 1

            while j < n and records[j][3] == current[3]:
                j += 1

            line_text = " ".join(
                w[0] for w in records[i:j]
            )

            if heading_like(line_text):
                marks["heading"].append(i)

        token = previous[0].rstrip("\"')]}”’")

        if (
            token.endswith((".", "?", "!"))
            and token.lower() not in abbreviations
            and not re.fullmatch(
                r"(?:[A-Za-z]\.)+",
                token,
            )
        ):
            marks["sentence"].append(i)

    return marks


# ============================================================
# RECURSIVE BOUNDARY SELECTION
# ============================================================

def choose_boundary(marks, priorities, low, cap):

    if not priorities:
        return cap, "word_limit"

    kind = priorities[0]

    seq = marks[kind]

    j = bisect_right(seq, cap) - 1

    if j >= 0 and seq[j] >= low:
        return seq[j], kind

    return choose_boundary(
        marks,
        priorities[1:],
        low,
        cap,
    )


def windows(
    n,
    marks,
    strategy,
    size=SIZE,
    overlap=OVERLAP,
):

    require(
        0 <= overlap < size,
        "Invalid chunk configuration",
    )

    if strategy == "fixed_words":

        for a, b in fixed.windows(
            n, size, overlap
        ):

            kind = (
                "run_end"
                if b == n
                else "word_limit"
            )

            yield a, b, kind

        return

    start = 0

    while start < n:

        cap = min(start + size, n)

        if cap == n:

            yield start, n, "run_end"
            break

        low = start + max(
            overlap + 1,
            (3 * size + 4) // 5,
        )

        end, kind = choose_boundary(
            marks,
            STRATEGIES[strategy],
            low,
            cap,
        )

        yield start, end, kind

        start = end - overlap


# ============================================================
# CONTROLLED TESTS
# ============================================================

def tests():

    empty = {
        k: []
        for k in (
            "heading",
            "segment",
            "sentence",
            "line",
        )
    }

    marks = {
        **empty,
        "segment": [8],
        "sentence": [9],
        "heading": [7],
    }

    r = list(
        windows(
            22,
            marks,
            "recursive_words",
            10,
            2,
        )
    )

    s = list(
        windows(
            22,
            marks,
            "structure_aware_words",
            10,
            2,
        )
    )

    line_records = [
        ("First.", "A", 0, 1),
        ("5.1", "B", 0, 3),
        ("Govern", "B", 1, 3),
        ("text", "B", 2, 4),
    ]

    detected = boundaries(line_records)

    checks = {

        "empty_input":
            list(
                windows(
                    0, empty, "recursive_words"
                )
            ) == [],

        "short_run":
            list(
                windows(
                    5,
                    empty,
                    "structure_aware_words",
                )
            ) == [(0, 5, "run_end")],

        "segment_priority":
            r[0] == (0, 8, "segment"),

        "heading_priority":
            s[0] == (0, 7, "heading"),

        "sentence_fallback":
            choose_boundary(
                {**empty, "sentence": [9]},
                STRATEGIES["recursive_words"],
                6,
                10,
            ) == (9, "sentence"),

        "line_fallback":
            choose_boundary(
                {**empty, "line": [8]},
                STRATEGIES["recursive_words"],
                6,
                10,
            ) == (8, "line"),

        "word_fallback":
            choose_boundary(
                empty,
                STRATEGIES["recursive_words"],
                6,
                10,
            ) == (10, "word_limit"),

        "boundary_detection":
            detected == {
                "heading": [1],
                "segment": [1],
                "sentence": [1],
                "line": [1, 3],
            },

        "full_coverage":
            all(
                {
                    i
                    for a, b, _ in seq
                    for i in range(a, b)
                } == set(range(22))
                for seq in (r, s)
            ),

        "exact_overlap":
            all(
                all(
                    x[1] - y[0] == 2
                    and y[1] > x[1]
                    for x, y in zip(seq, seq[1:])
                )
                for seq in (r, s)
            ),

        "maximum_size":
            all(
                0 < b - a <= 10
                for seq in (r, s)
                for a, b, _ in seq
            ),

        "no_overlap_only_tail":
            list(
                windows(
                    201,
                    empty,
                    "recursive_words",
                )
            )[-1] == (160, 201, "run_end"),
    }

    print("\nCONTROLLED TESTS")

    for name, passed in checks.items():

        print(
            ("PASS" if passed else "FAIL")
            + " - "
            + name
        )

    require(
        all(checks.values()),
        "Controlled tests failed",
    )

    return checks


# ============================================================
# LOAD AND VERIFY STEP 10 INPUTS
# ============================================================

def load_runs():

    native, pages, segments, upstream = (
        fixed.validate_inputs()
    )

    runs = {}

    ordered_pages = sorted(
        pages.items(),
        key=lambda pair: (
            pair[1]["document_id"],
            int(pair[1]["page_number"]),
        ),
    )

    for pid, p in ordered_pages:

        source = fixed.lines_of(
            native[pid]["text"]
        )

        grouped = fixed.safe_runs(
            [
                segments[s]
                for s in p["segment_ids"]
            ],
            source,
        )

        for n, run in enumerate(grouped, 1):

            words = fixed.word_records(run)

            require(
                bool(words),
                "Empty eligible run",
            )

            rid = f"{pid}_R{n:03}"

            runs[rid] = (
                p,
                words,
                boundaries(words),
            )

    require(
        sum(
            len(w)
            for _, w, _ in runs.values()
        ) == upstream["eligible_words"],
        "Input word coverage mismatch",
    )

    return runs, pages, segments, upstream


# ============================================================
# GENERATE CHUNKS
# ============================================================

def generate(path, strategy, runs):

    seen = {}
    numbers = Counter()

    prefix = (
        "R"
        if strategy == "recursive_words"
        else "S"
    )

    with path.open(
        "w", encoding="utf-8"
    ) as f:

        for rid, (page, words, marks) in runs.items():

            for a, b, kind in windows(
                len(words),
                marks,
                strategy,
            ):

                pid = page["page_id"]

                numbers[pid] += 1

                cid = (
                    f"{pid}_{prefix}"
                    f"{numbers[pid]:04}"
                )

                portion = words[a:b]

                content = " ".join(
                    w[0] for w in portion
                )

                digest = fixed.sha_text(content)

                duplicate = seen.get(digest)

                seen.setdefault(digest, cid)

                spans = fixed.source_spans(
                    portion
                )

                c = {
                    k: page.get(k)
                    for k in META
                }

                c.update(
                    chunk_id=cid,
                    run_id=rid,
                    strategy=strategy,
                    target_words=SIZE,
                    overlap_words=OVERLAP,
                    run_word_start=a,
                    run_word_end_exclusive=b,
                    word_count=b - a,
                    text=content,
                    start_line=spans[0]["start_line"],
                    end_line=spans[-1]["end_line"],
                    source_spans=spans,
                    duplicate_of=duplicate,
                    boundary_type=kind,
                    evidence_type="native_text_candidate",
                    ocr_evidence_enabled=False,
                    table_cell_evidence_enabled=False,
                )

                f.write(
                    json.dumps(
                        c,
                        ensure_ascii=True,
                        allow_nan=False,
                    )
                    + "\n"
                )


# ============================================================
# OUTPUT INTEGRITY VERIFICATION
# ============================================================

def verify(path, strategy, runs):

    seen_ids = set()
    seen_text = {}

    observed = defaultdict(list)
    doc_counts = defaultdict(Counter)

    kinds = Counter()

    lengths = []
    examples = []

    sample_docs = set()

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            c = json.loads(line)

            cid = c["chunk_id"]

            require(
                cid not in seen_ids,
                "Duplicate chunk ID",
            )

            seen_ids.add(cid)

            rid = c["run_id"]

            page, words, _ = runs[rid]

            require(
                all(
                    c.get(k) == page.get(k)
                    for k in META
                ),
                "Source metadata mismatch: " + cid,
            )

            a = c["run_word_start"]
            b = c["run_word_end_exclusive"]

            require(
                0 <= a < b <= len(words)
                and b - a <= SIZE,
                "Invalid window: " + cid,
            )

            require(
                c["strategy"] == strategy
                and c["target_words"] == SIZE
                and c["overlap_words"] == OVERLAP,
                "Unexpected strategy/configuration",
            )

            expected_text = " ".join(
                w[0] for w in words[a:b]
            )

            require(
                c["word_count"] == b - a
                and c["text"] == expected_text,
                "Word preservation failed: " + cid,
            )

            spans = fixed.source_spans(words[a:b])

            require(
                c["source_spans"] == spans
                and c["start_line"]
                == spans[0]["start_line"]
                and c["end_line"]
                == spans[-1]["end_line"],
                "Source span mismatch: " + cid,
            )

            require(
                c["evidence_type"]
                == "native_text_candidate"
                and c["ocr_evidence_enabled"] is False
                and c["table_cell_evidence_enabled"]
                is False
                and not fixed.suspicious(c["text"]),
                "Evidence policy failed",
            )

            digest = fixed.sha_text(c["text"])

            require(
                c["duplicate_of"]
                == seen_text.get(digest),
                "Duplicate reference mismatch",
            )

            seen_text.setdefault(digest, cid)

            if strategy != "fixed_words":

                kind = c["boundary_type"]

            else:

                kind = (
                    "run_end"
                    if b == len(words)
                    else "word_limit"
                )

            observed[rid].append((a, b, kind))

            kinds[kind] += 1

            lengths.append(b - a)

            dc = doc_counts[page["document_id"]]

            dc["chunks"] += 1
            dc["word_occurrences"] += b - a

            dc["duplicate_chunks"] += (
                c["duplicate_of"] is not None
            )

            dc["short_chunks_under_50"] += (
                b - a < 50
            )

            if (
                page["document_id"] not in sample_docs
                and b - a >= 50
            ):

                examples.append(c)

                sample_docs.add(
                    page["document_id"]
                )

    require(
        set(observed) == set(runs),
        "Missing/extra runs",
    )

    covered = 0
    overlap = 0

    for rid, (p, words, marks) in runs.items():

        actual = sorted(observed[rid])

        expected = list(
            windows(
                len(words),
                marks,
                strategy,
            )
        )

        require(
            actual == expected,
            "Window/boundary mismatch: " + rid,
        )

        end = 0

        for a, b, _ in actual:

            require(
                a <= end < b,
                "Gap or overlap-only window",
            )

            overlap += end - a
            covered += b - end

            end = b

        require(
            end == len(words),
            "Incomplete run coverage",
        )

        doc_counts[
            p["document_id"]
        ]["eligible_words"] += len(words)

    eligible = sum(
        len(w)
        for _, w, _ in runs.values()
    )

    require(
        covered == eligible
        and sum(lengths) == covered + overlap
        and overlap
        == (len(lengths) - len(runs)) * OVERLAP,
        "Coverage/overlap mismatch",
    )

    metrics = dict(
        strategy=strategy,
        chunks=len(lengths),
        min_words=min(lengths),
        max_words=max(lengths),

        mean_words=round(
            sum(lengths) / len(lengths),
            2,
        ),

        eligible_words=eligible,
        covered_words=covered,
        word_coverage_pct=100.0,

        overlap_word_occurrences=overlap,

        chunk_word_occurrences=sum(lengths),

        short_chunks_under_50=sum(
            n < 50 for n in lengths
        ),

        duplicate_chunks=sum(
            d["duplicate_chunks"]
            for d in doc_counts.values()
        ),

        word_limit_boundaries=kinds["word_limit"],
        heading_boundaries=kinds["heading"],
        segment_boundaries=kinds["segment"],
        sentence_boundaries=kinds["sentence"],
        line_boundaries=kinds["line"],
        run_end_boundaries=kinds["run_end"],
    )

    docs = [
        dict(
            strategy=strategy,
            document_id=doc,
            **dict(dc),
        )
        for doc, dc in sorted(doc_counts.items())
    ]

    return metrics, docs, examples


# ============================================================
# CSV EXPORT
# ============================================================

def save_csv(path, rows):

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


# ============================================================
# HTML DASHBOARD
# ============================================================

def dashboard(path, metrics, examples):

    esc = lambda x: html.escape(
        str(x),
        quote=True,
    )

    keys = [
        "strategy",
        "chunks",
        "mean_words",
        "short_chunks_under_50",
        "word_coverage_pct",
        "heading_boundaries",
        "segment_boundaries",
        "sentence_boundaries",
        "line_boundaries",
        "word_limit_boundaries",
    ]

    table = "<tr>" + "".join(
        "<th>"
        + esc(k.replace("_", " ").title())
        + "</th>"
        for k in keys
    ) + "</tr>"

    for m in metrics:

        table += "<tr>" + "".join(
            "<td>"
            + esc(m[k])
            + "</td>"
            for k in keys
        ) + "</tr>"

    samples = ""

    for name, rows in examples.items():

        samples += (
            "<h2>"
            + esc(name)
            + " | examples</h2>"
        )

        for c in rows[:5]:

            samples += (
                f"<section>"
                f"<h3>{esc(c['chunk_id'])}</h3>"
                f"<p>{esc(c['title'])} | "
                f"PDF page {c['page_number']} | "
                f"{c['word_count']} words</p>"
                f"<p>Boundary: "
                f"{esc(c.get('boundary_type', 'fixed'))}"
                f" | Source lines "
                f"{c['start_line']}–{c['end_line']}</p>"
                f"<pre>{esc(c['text'])}</pre>"
                f"</section>"
            )

    page_html = """
<!doctype html>
<html lang="en">
<meta charset="utf-8">

<title>DocuMind AI | Chunking Strategies</title>

<style>

body {
    background: #121824;
    color: #e5eef8;
    font: 15px system-ui;
    padding: 28px;
    max-width: 1450px;
    margin: auto;
}

h1, h2 {
    color: #62cfe9;
}

section {
    background: #202b3b;
    padding: 18px;
    margin: 12px 0;
    border-radius: 12px;
}

table {
    border-collapse: collapse;
    width: 100%;
    background: #202b3b;
}

td, th {
    text-align: left;
    padding: 12px;
    border-bottom: 1px solid #425467;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.scroll {
    overflow-x: auto;
}

a {
    color: #62cfe9;
}

</style>

<h1>
DOCUMIND AI | Recursive and Structure-Aware Chunking
</h1>

<p>
200-word maximum / 40-word overlap /
identical eligible native text.
</p>

<p>
Heading and sentence boundaries are heuristic.
These are structural statistics,
not retrieval accuracy.
</p>

<p>
<a href="strategy_metrics.csv">Strategy metrics CSV</a>
|
<a href="document_metrics.csv">Document metrics CSV</a>
|
<a href="chunking_summary.json">Summary JSON</a>
</p>

<div class="scroll">
<table>
"""

    page_html += table
    page_html += "</table></div>"
    page_html += samples
    page_html += "</html>"

    path.write_text(
        page_html,
        encoding="utf-8",
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    started = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 12 - RECURSIVE AND STRUCTURE-AWARE CHUNKING")
    print("=" * 60)

    checks = tests()

    print("\nValidating Step 10 inputs...")

    runs, pages, segments, upstream = load_runs()

    baseline = fixed.read_json(
        BASELINE / "fixed_chunking_summary.json"
    )

    require(
        baseline["stage_passed"] is True
        and baseline["target_words"] == SIZE
        and baseline["overlap_words"] == OVERLAP
        and baseline["eligible_words"]
        == upstream["eligible_words"]
        and baseline["native_runs"] == len(runs),
        "Step 11 baseline mismatch",
    )

    print("\nRe-verifying Step 11 baseline...")

    m, d, e = verify(
        BASELINE / "chunks_fixed.jsonl",
        "fixed_words",
        runs,
    )

    for key in (
        "chunks",
        "covered_words",
        "chunk_word_occurrences",
        "overlap_word_occurrences",
        "duplicate_chunks",
    ):

        require(
            m[key] == baseline[key],
            "Baseline summary mismatch: " + key,
        )

    metrics = [m]
    docs = d

    examples = {
        "fixed_words": e
    }

    out = (
        ROOT
        / "outputs"
        / "recursive_structure_chunking"
        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    out.mkdir(parents=True)

    for strategy in STRATEGIES:

        print(
            "\nGenerating and verifying:",
            strategy,
        )

        filename = (
            "chunks_recursive.jsonl"
            if strategy == "recursive_words"
            else "chunks_structure_aware.jsonl"
        )

        path = out / filename

        generate(path, strategy, runs)

        m, d, e = verify(
            path,
            strategy,
            runs,
        )

        metrics.append(m)
        docs.extend(d)

        examples[strategy] = e

    save_csv(
        out / "strategy_metrics.csv",
        metrics,
    )

    save_csv(
        out / "document_metrics.csv",
        docs,
    )

    summary = dict(

        project="DocuMind AI",

        step=12,

        documents=len({
            p["document_id"]
            for p in pages.values()
        }),

        processed_pages=len(pages),

        eligible_pages=sum(
            bool(p["segment_ids"])
            for p in pages.values()
        ),

        input_segments=len(segments),

        native_runs=len(runs),

        eligible_words=upstream["eligible_words"],

        target_words=SIZE,

        overlap_words=OVERLAP,

        baseline_reverified=True,

        strategy_results=metrics,

        source_spans_verified=True,

        page_and_gap_boundaries_verified=True,

        overlap_verified=True,

        duplicate_chunks_removed=0,

        ocr_retrieval_enabled=False,

        table_cell_retrieval_enabled=False,

        controlled_tests=checks,

        stage_passed=True,

        scope=(
            "Heuristic recursive boundary selection; "
            "eligible native-word coverage only, "
            "not semantic accuracy or retrieval performance."
        ),

        processing_seconds=round(
            time.perf_counter() - started,
            2,
        ),
    )

    dashboard(
        out / "structure_chunking_dashboard.html",
        metrics,
        examples,
    )

    (
        out / "chunking_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("STEP 12 CHUNKING SUMMARY")
    print("=" * 60)

    print(
        json.dumps(summary, indent=2)
    )

    print("\nOutputs saved:", out)

    print("STEP 12 EXECUTION FINISHED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            tests()

            print("\nALL CONTROLLED TESTS PASSED")

        else:

            main()

    except Exception as exc:

        print(
            "STEP 12 STOPPED:",
            exc,
            file=sys.stderr,
        )

        sys.exit(1)