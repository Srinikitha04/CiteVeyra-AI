import argparse
import csv
import hashlib
import html
import json
import math
import sys
import time

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import step11_fixed_size_chunking as fixed
import step12_recursive_structure_chunking as step12


ROOT = Path(__file__).resolve().parents[1]

RUN11 = (
    ROOT
    / "outputs"
    / "fixed_size_chunking"
    / "run_20261224_174433_400959"
)

RUN12 = (
    ROOT
    / "outputs"
    / "recursive_structure_chunking"
    / "run_20261224_175534_666723"
)

FILES = {
    "fixed_words":
        RUN11 / "chunks_fixed.jsonl",

    "recursive_words":
        RUN12 / "chunks_recursive.jsonl",

    "structure_aware_words":
        RUN12 / "chunks_structure_aware.jsonl",
}

SPAN_LENGTHS = (25, 50, 100, 150)

TYPES = (
    "heading",
    "segment",
    "sentence",
    "line",
)

require = fixed.require


# ============================================================
# STATISTICAL UTILITIES
# ============================================================

def pct(a, b):

    return round(100 * a / b, 4) if b else None


def quantile(values, p):

    values = sorted(values)

    index = max(
        0,
        math.ceil(p * len(values)) - 1,
    )

    return values[index]


def covered_span_starts(intervals, length):

    """
    Count unique source-span starting positions
    fully contained within a single chunk.
    """

    total = 0
    right = -1

    for a, b in sorted(intervals):

        last = b - length

        if last < a:
            continue

        first = max(a, right + 1)

        if last >= first:

            total += last - first + 1

        right = max(right, last)

    return total


def natural_kind(pos, marks):

    for kind in TYPES:

        if pos in marks[kind]:

            return kind

    return "inside_line"


def short_reason(a, b, n):

    if b - a >= 50:

        return "not_short"

    if n < 50:

        return "short_source_run"

    if b == n:

        return "short_tail"

    return "short_other"


# ============================================================
# CONTROLLED TESTS
# ============================================================

def tests():

    windows = [
        (0, 200),
        (160, 360),
    ]

    marks = dict(
        heading=[160],
        segment=[160, 200],
        sentence=[175],
        line=[160, 200, 240],
    )

    checks = {

        "25_word_full_coverage":
            covered_span_starts(
                windows, 25
            ) == 336,

        "41_word_full_coverage":
            covered_span_starts(
                windows, 41
            ) == 320,

        "50_word_span_gap":
            covered_span_starts(
                windows, 50
            ) == 302,

        "100_word_span_gap":
            covered_span_starts(
                windows, 100
            ) == 202,

        "short_run_no_long_span":
            covered_span_starts(
                [(0, 12)], 25
            ) == 0,

        "overlap_not_double_counted":
            covered_span_starts(
                [(0, 20), (5, 25)], 5
            ) == 21,

        "heading_priority":
            natural_kind(
                160, marks
            ) == "heading",

        "fixed_end_can_be_natural":
            natural_kind(
                200, marks
            ) == "segment",

        "interior_cut_detection":
            natural_kind(
                199, marks
            ) == "inside_line",

        "short_source_run":
            short_reason(
                0, 20, 20
            ) == "short_source_run",

        "short_tail":
            short_reason(
                160, 201, 201
            ) == "short_tail",

        "percent_zero_denominator":
            pct(0, 0) is None,

        "quantile":
            quantile(
                [5, 1, 4, 2, 3], 0.5
            ) == 3,
    }

    print("\nCONTROLLED TESTS")

    for name, ok in checks.items():

        print(
            ("PASS" if ok else "FAIL")
            + " - "
            + name
        )

    require(
        all(checks.values()),
        "Controlled tests failed",
    )

    return checks


# ============================================================
# ARTIFACT INTEGRITY
# ============================================================

def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


# ============================================================
# STRATEGY EXPERIMENT
# ============================================================

def audit(path, strategy, runs, expected):

    before = time.perf_counter()

    sha_before = file_hash(path)

    # Verify source references, offsets,
    # word coverage and overlap.

    m, _, _ = step12.verify(
        path,
        strategy,
        runs,
    )

    require(
        m == expected,
        "Step 12 summary mismatch: " + strategy,
    )

    windows = defaultdict(list)
    lengths = []

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            c = json.loads(line)

            windows[c["run_id"]].append(
                (
                    c["run_word_start"],
                    c["run_word_end_exclusive"],
                )
            )

            lengths.append(
                c["word_count"]
            )

    require(
        set(windows) == set(runs),
        "Run set mismatch",
    )

    totals = Counter()

    per_doc = defaultdict(Counter)

    spans = Counter()

    for rid, (page, words, marks) in runs.items():

        n = len(words)

        intervals = sorted(windows[rid])

        windows[rid] = intervals

        dc = per_doc[
            page["document_id"]
        ]

        local = Counter(
            native_runs=1,
            eligible_words=n,
            chunks=len(intervals),
        )

        for a, b in intervals:

            local["word_occurrences"] += b - a

            reason = short_reason(a, b, n)

            if reason != "not_short":

                local[reason] += 1

            # Classify actual internal end boundaries.

            if b < n:

                local["internal_ends"] += 1

                kind = natural_kind(b, marks)

                local["end_" + kind] += 1

            # Classify actual internal start boundaries.

            if a > 0:

                local["internal_starts"] += 1

                kind = natural_kind(a, marks)

                local["start_" + kind] += 1

        # Exact contiguous source-span experiment.

        for length in SPAN_LENGTHS:

            possible = max(
                0,
                n - length + 1,
            )

            whole = covered_span_starts(
                intervals,
                length,
            )

            require(
                0 <= whole <= possible,
                "Span count out of range",
            )

            spans[length, "possible"] += possible

            spans[length, "contained"] += whole

        dc.update(local)

        totals.update(local)

    # Verify experimental accounting.

    require(
        totals["eligible_words"]
        == m["covered_words"]

        and totals["chunks"]
        == m["chunks"],

        "Chunk or word accounting error",
    )

    short = (
        totals["short_source_run"]
        + totals["short_tail"]
        + totals["short_other"]
    )

    require(
        short == m["short_chunks_under_50"],
        "Short chunk accounting mismatch",
    )

    require(
        totals["internal_ends"]
        == totals["internal_starts"]
        == m["chunks"] - len(runs),

        "Split accounting mismatch",
    )

    require(
        sum(
            totals["end_" + k]
            for k in (*TYPES, "inside_line")
        ) == totals["internal_ends"],

        "End classification mismatch",
    )

    require(
        sum(
            totals["start_" + k]
            for k in (*TYPES, "inside_line")
        ) == totals["internal_starts"],

        "Start classification mismatch",
    )

    require(
        totals["word_occurrences"]
        == m["chunk_word_occurrences"],

        "Occurrence mismatch",
    )

    sha_after = file_hash(path)

    require(
        sha_before == sha_after,
        "Input changed during audit",
    )

    row = dict(

        strategy=strategy,

        chunks=m["chunks"],

        eligible_words=m["eligible_words"],

        covered_words=m["covered_words"],

        word_coverage_pct=m["word_coverage_pct"],

        mean_words=m["mean_words"],

        p10_words=quantile(lengths, 0.1),

        median_words=quantile(lengths, 0.5),

        p90_words=quantile(lengths, 0.9),

        short_chunks=short,

        short_chunk_pct=pct(
            short, m["chunks"]
        ),

        short_source_run_chunks=
            totals["short_source_run"],

        short_tail_chunks=
            totals["short_tail"],

        other_short_chunks=
            totals["short_other"],

        duplicate_chunks=
            m["duplicate_chunks"],

        overlap_words=
            m["overlap_word_occurrences"],

        overlap_overhead_pct=pct(
            m["overlap_word_occurrences"],
            m["eligible_words"],
        ),

        internal_ends=
            totals["internal_ends"],

        natural_end_pct=pct(
            totals["internal_ends"]
            - totals["end_inside_line"],
            totals["internal_ends"],
        ),

        natural_start_pct=pct(
            totals["internal_starts"]
            - totals["start_inside_line"],
            totals["internal_starts"],
        ),

        heading_aligned_ends=
            totals["end_heading"],

        inside_line_ends=
            totals["end_inside_line"],

        inside_line_starts=
            totals["start_inside_line"],

        jsonl_bytes=path.stat().st_size,

        jsonl_mib=round(
            path.stat().st_size / 1024**2,
            3,
        ),

        input_sha256=sha_after,

        verification_audit_seconds=round(
            time.perf_counter() - before,
            3,
        ),
    )

    docs = []

    for doc, dc in sorted(per_doc.items()):

        docs.append(
            dict(
                strategy=strategy,

                document_id=doc,

                native_runs=dc["native_runs"],

                eligible_words=dc["eligible_words"],

                chunks=dc["chunks"],

                word_occurrences=
                    dc["word_occurrences"],

                short_source_run_chunks=
                    dc["short_source_run"],

                short_tail_chunks=
                    dc["short_tail"],

                other_short_chunks=
                    dc["short_other"],

                internal_ends=
                    dc["internal_ends"],

                inside_line_ends=
                    dc["end_inside_line"],

                natural_end_pct=pct(
                    dc["internal_ends"]
                    - dc["end_inside_line"],
                    dc["internal_ends"],
                ),
            )
        )

    span_rows = [

        dict(

            strategy=strategy,

            span_words=L,

            possible_source_spans=
                spans[L, "possible"],

            contained_in_one_chunk=
                spans[L, "contained"],

            fragmented_spans=
                spans[L, "possible"]
                - spans[L, "contained"],

            containment_pct=pct(
                spans[L, "contained"],
                spans[L, "possible"],
            ),
        )

        for L in SPAN_LENGTHS
    ]

    return row, docs, span_rows, windows


# ============================================================
# PAIRED REAL-DOCUMENT EXAMPLES
# ============================================================

def samples(runs, all_windows):

    result = []

    docs = set()

    for rid, (p, words, marks) in runs.items():

        if (
            p["document_id"] in docs
            or len(words) <= 200
        ):

            continue

        firsts = {
            s: all_windows[s][rid][0][1]
            for s in FILES
        }

        if len(set(firsts.values())) < 2:

            continue

        docs.add(
            p["document_id"]
        )

        for s, pos in firsts.items():

            result.append(

                dict(

                    run_id=rid,

                    document_id=p["document_id"],

                    title=p["title"],

                    page_number=p["page_number"],

                    strategy=s,

                    first_chunk_end=pos,

                    boundary=natural_kind(
                        pos,
                        marks,
                    ),

                    before=" ".join(
                        w[0]
                        for w in words[
                            max(0, pos - 12):pos
                        ]
                    ),

                    after=" ".join(
                        w[0]
                        for w in words[
                            pos:pos + 12
                        ]
                    ),
                )
            )

        if len(docs) >= 10:

            break

    return result


# ============================================================
# CSV EXPORT
# ============================================================

def csv_out(path, rows):

    require(
        bool(rows),
        "Empty CSV",
    )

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
# EXPERIMENT DASHBOARD
# ============================================================

def dashboard(path, rows, span_rows, examples):

    esc = lambda x: html.escape(
        str(x),
        quote=True,
    )

    def table(data, keys):

        result = (
            "<div class='scroll'><table><tr>"
        )

        result += "".join(
            "<th>"
            + esc(k.replace("_", " ").title())
            + "</th>"
            for k in keys
        )

        result += "</tr>"

        for r in data:

            result += "<tr>"

            result += "".join(

                "<td>"
                + esc(
                    r[k]
                    if r[k] is not None
                    else "N/A"
                )
                + "</td>"

                for k in keys
            )

            result += "</tr>"

        result += "</table></div>"

        return result

    labels = {

        "fixed_words":
            "Fixed",

        "recursive_words":
            "Recursive",

        "structure_aware_words":
            "Structure-aware",
    }

    bars = ""

    for L in SPAN_LENGTHS:

        bars += (
            f"<h3>{L}-word contiguous source spans</h3>"
        )

        for r in span_rows:

            if r["span_words"] != L:
                continue

            v = r["containment_pct"]

            value_label = (
                str(v) + "%"
                if v is not None
                else "N/A"
            )

            bars += (
                f"<div class='barrow'>"
                f"<span>{esc(labels[r['strategy']])}</span>"
                f"<div class='track'>"
                f"<div class='bar' "
                f"style='width:{v or 0}%'></div>"
                f"</div>"
                f"<b>{esc(value_label)}</b>"
                f"</div>"
            )

    sample_html = ""

    for r in examples:

        sample_html += (

            f"<section>"

            f"<h3>{esc(r['run_id'])} | "
            f"{esc(labels[r['strategy']])}</h3>"

            f"<p>{esc(r['title'])} | "
            f"PDF page {r['page_number']} | "
            f"cut at word {r['first_chunk_end']} | "
            f"{esc(r['boundary'])}</p>"

            f"<p class='excerpt'>"
            f"{esc(r['before'])} "
            f"<strong> &#124; CUT &#124; </strong>"
            f"{esc(r['after'])}</p>"

            f"</section>"
        )

    page = """
<!doctype html>

<html lang="en">

<meta charset="utf-8">

<title>DocuMind AI | Chunking Experiment</title>

<style>

body {
    background: #121824;
    color: #e5eef8;
    font: 15px system-ui;
    max-width: 1460px;
    margin: auto;
    padding: 28px;
}

h1, h2, h3, a {
    color: #62cfe9;
}

section, .track, table {
    background: #202b3b;
}

section {
    padding: 14px;
    margin: 12px 0;
    border-radius: 10px;
}

.scroll {
    overflow-x: auto;
}

td, th {
    padding: 12px;
    border-bottom: 1px solid #425467;
    text-align: left;
}

table {
    border-collapse: collapse;
    width: 100%;
}

.barrow {
    display: grid;
    grid-template-columns: 130px 1fr 90px;
    gap: 12px;
    align-items: center;
    margin: 8px 0;
}

.track {
    height: 18px;
    border-radius: 4px;
}

.bar {
    background: #4bc7b5;
    height: 100%;
    border-radius: 4px;
}

.excerpt {
    line-height: 1.6;
}

strong {
    color: #f5c76a;
}

</style>

<h1>
DOCUMIND AI | Chunking Strategy Experiment
</h1>

<p>
Same eligible native words,
200-word maximum, 40-word overlap.
Native reading-order and table-text defects remain.
</p>

<p>
Natural boundary alignment uses heuristic labels.
Exact span containment is a structural proxy,
not retrieval or answer accuracy.
</p>

<p>
<a href="strategy_experiment_metrics.csv">
Strategy metrics
</a>
|
<a href="document_experiment_metrics.csv">
Document metrics
</a>
|
<a href="span_containment_metrics.csv">
Span metrics
</a>
|
<a href="experiment_summary.json">
Summary
</a>
</p>

<h2>Structural comparison</h2>
"""

    page += table(
        rows,
        [
            "strategy",
            "chunks",
            "median_words",
            "short_chunk_pct",
            "short_source_run_chunks",
            "short_tail_chunks",
            "natural_end_pct",
            "natural_start_pct",
            "overlap_overhead_pct",
            "jsonl_mib",
        ],
    )

    page += (
        "<h2>Contiguous span containment</h2>"
        "<p>Percentage of eligible word intervals "
        "fully included within one chunk; spans do "
        "not cross excluded lines or PDF pages.</p>"
        + bars
    )

    page += (
        "<h2>Span counts</h2>"
        + table(
            span_rows,
            list(span_rows[0]),
        )
    )

    page += (
        "<h2>Paired real-document split examples</h2>"
        "<p>Illustrative changed first cuts "
        "from up to ten documents, "
        "not a representative accuracy sample.</p>"
        + (
            sample_html
            or "<p>No differing first cuts were found.</p>"
        )
        + "</html>"
    )

    path.write_text(
        page,
        encoding="utf-8",
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    started = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 13 - CHUNKING STRATEGY EXPERIMENT")
    print("=" * 60)

    checks = tests()

    print("\nValidating eligible document text...")

    runs, pages, segments, upstream = (
        step12.load_runs()
    )

    previous = fixed.read_json(

        RUN12 / "chunking_summary.json"

    )

    require(

        previous["stage_passed"] is True

        and previous["baseline_reverified"] is True

        and previous["eligible_words"]
        == upstream["eligible_words"]

        and previous["native_runs"] == len(runs)

        and previous["target_words"] == 200

        and previous["overlap_words"] == 40,

        "Step 12 gate failed",
    )

    expected = {

        m["strategy"]: m

        for m in previous["strategy_results"]
    }

    require(
        set(expected) == set(FILES),
        "Strategy mismatch",
    )

    rows = []
    docs = []
    span_rows = []

    all_windows = {}

    for strategy, path in FILES.items():

        print("\nAuditing", strategy)

        row, d, s, w = audit(
            path,
            strategy,
            runs,
            expected[strategy],
        )

        rows.append(row)

        docs.extend(d)

        span_rows.extend(s)

        all_windows[strategy] = w

    for L in SPAN_LENGTHS:

        counts = {

            r["possible_source_spans"]

            for r in span_rows

            if r["span_words"] == L
        }

        require(
            len(counts) == 1,
            "Different eligible span denominators",
        )

    print("\nCreating paired boundary examples...")

    examples = samples(
        runs,
        all_windows,
    )

    out = (

        ROOT
        / "outputs"
        / "chunking_strategy_experiment"
        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    out.mkdir(parents=True)

    csv_out(
        out / "strategy_experiment_metrics.csv",
        rows,
    )

    csv_out(
        out / "document_experiment_metrics.csv",
        docs,
    )

    csv_out(
        out / "span_containment_metrics.csv",
        span_rows,
    )

    if examples:

        csv_out(
            out / "paired_boundary_examples.csv",
            examples,
        )

    summary = dict(

        project="DocuMind AI",

        step=13,

        documents=len({
            p["document_id"]
            for p in pages.values()
        }),

        processed_pages=len(pages),

        native_runs=len(runs),

        eligible_words=upstream["eligible_words"],

        compared_strategies=3,

        chunk_artifacts_reverified=True,

        identical_span_denominators=True,

        strategy_metrics=rows,

        span_containment=span_rows,

        paired_example_groups=len(examples) // 3,

        controlled_tests=checks,

        stage_passed=True,

        final_strategy_selected=False,

        retrieval_evaluated=False,

        semantic_accuracy_evaluated=False,

        ocr_retrieval_enabled=False,

        table_cell_retrieval_enabled=False,

        scope=(

            "Structural experiment on eligible "
            "native words, not retrieval accuracy. "
            "JSONL storage is measured; audit time "
            "is not chunk generation time."
        ),

        processing_seconds=round(
            time.perf_counter() - started,
            2,
        ),
    )

    dashboard(

        out / "chunking_experiment_dashboard.html",

        rows,

        span_rows,

        examples,
    )

    (

        out / "experiment_summary.json"

    ).write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8",
    )

    print("\n" + "=" * 60)

    print("STEP 13 CHUNKING EXPERIMENT SUMMARY")

    print("=" * 60)

    print(
        json.dumps(summary, indent=2)
    )

    print("\nOutputs saved:", out)

    print("STEP 13 EXECUTION FINISHED")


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
            "STEP 13 STOPPED:",
            exc,
            file=sys.stderr,
        )

        sys.exit(1)