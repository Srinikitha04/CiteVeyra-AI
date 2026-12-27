import argparse
import csv
import html
import json
import math
import re
import sys
import tempfile
import time
import unicodedata

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import step14_text_embeddings as s14


s13 = s14.step13
require = s14.require

ROOT = Path(__file__).resolve().parents[1]

RUN16 = ROOT / "outputs/vector_database/run_20261225_151750_675402"

OUTPUT = ROOT / "outputs/bm25_keyword_search"

STRATEGIES = (
    "fixed_words",
    "recursive_words",
    "structure_aware_words"
)

K1 = 1.5
B = 0.75
K = 5

TOKEN_PATTERN = re.compile(
    r"[^\W_]+",
    re.UNICODE
)


# ============================================================
# UTILITIES
# ============================================================

def tokens(text):

    return TOKEN_PATTERN.findall(
        unicodedata.normalize(
            "NFKC",
            text
        ).casefold()
    )


def sha(path):

    return s13.file_hash(path)


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=True,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def relative(path):

    return path.resolve().relative_to(
        ROOT.resolve()
    ).as_posix()


# ============================================================
# BUILD BM25 INVERTED INDEX
# ============================================================

def build(texts):

    postings = defaultdict(list)

    lengths = []

    for row, text in enumerate(texts):

        counts = Counter(tokens(text))

        lengths.append(
            sum(counts.values())
        )

        for term, count in counts.items():

            postings[term].append(
                (row, count)
            )

    vocab = sorted(postings)

    offsets = [0]
    ids = []
    tf = []

    for term in vocab:

        for row, count in postings[term]:

            ids.append(row)
            tf.append(count)

        offsets.append(len(ids))

    arrays = dict(
        offsets=np.asarray(
            offsets, dtype=np.int64
        ),
        ids=np.asarray(
            ids, dtype=np.int32
        ),
        tf=np.asarray(
            tf, dtype=np.int32
        ),
        lengths=np.asarray(
            lengths, dtype=np.int32
        )
    )

    return prepare(vocab, arrays)


# ============================================================
# VERIFY INDEX STRUCTURE AND CALCULATE IDF
# ============================================================

def prepare(vocab, arrays):

    require(
        set(arrays) == {
            "offsets",
            "ids",
            "tf",
            "lengths"
        },
        "Invalid index array names"
    )

    o = arrays["offsets"]
    ids = arrays["ids"]
    tf = arrays["tf"]
    lengths = arrays["lengths"]

    require(
        all(
            x.ndim == 1
            and x.dtype.kind in "iu"
            for x in arrays.values()
        ),
        "Invalid index array types"
    )

    n = len(lengths)

    require(
        n > 0
        and len(vocab) > 0
        and np.all(lengths >= 0)
        and lengths.sum() > 0,
        "Empty index"
    )

    require(
        vocab == sorted(set(vocab))
        and all(
            isinstance(t, str) and t
            for t in vocab
        ),
        "Invalid vocabulary"
    )

    require(
        len(o) == len(vocab) + 1
        and o[0] == 0
        and o[-1] == len(ids) == len(tf)
        and np.all(np.diff(o) > 0),
        "Broken posting offsets"
    )

    require(
        np.all((ids >= 0) & (ids < n))
        and np.all(tf > 0),
        "Invalid postings"
    )

    for a, z in zip(o[:-1], o[1:]):

        require(
            np.all(np.diff(ids[a:z]) > 0),
            "Invalid posting row order or duplicates"
        )

    totals = np.bincount(
        ids,
        weights=tf,
        minlength=n
    )

    require(
        np.array_equal(totals, lengths),
        "Token accounting mismatch"
    )

    df = np.diff(o).astype(np.float64)

    idf = np.log1p(
        (n - df + 0.5) / (df + 0.5)
    )

    avg = float(lengths.mean())

    norm = K1 * (
        1 - B
        + B * lengths.astype(np.float64) / avg
    )

    return dict(
        vocab=vocab,
        arrays=arrays,
        lookup={
            t: i
            for i, t in enumerate(vocab)
        },
        idf=idf,
        avgdl=avg,
        norm=norm,
        n=n
    )


# ============================================================
# BM25 KEYWORD SEARCH
# ============================================================

def search(index, query, k=K):

    require(
        k > 0,
        "Invalid top-k"
    )

    arr = index["arrays"]

    scores = np.zeros(
        index["n"],
        dtype=np.float64
    )

    for term in dict.fromkeys(tokens(query)):

        j = index["lookup"].get(term)

        if j is None:

            continue

        start, end = arr["offsets"][j:j + 2]

        ids = arr["ids"][start:end]

        tf = arr["tf"][start:end].astype(
            np.float64
        )

        scores[ids] += (
            index["idf"][j]
            * tf
            * (K1 + 1)
            / (tf + index["norm"][ids])
        )

    require(
        np.isfinite(scores).all(),
        "Nonfinite BM25 score"
    )

    positive = np.flatnonzero(
        scores > 0
    )

    top = positive[
        np.argsort(
            -scores[positive],
            kind="stable"
        )[:k]
    ]

    return [
        (int(row), float(scores[row]))
        for row in top
    ]


# ============================================================
# PERSISTENCE AND RELOADING
# ============================================================

def load_index(vpath, apath):

    vocab = read_json(vpath)

    with np.load(
        apath,
        allow_pickle=False
    ) as f:

        arrays = {
            key: f[key]
            for key in f.files
        }

    return prepare(vocab, arrays)


def persist(index, vpath, apath):

    write_json(
        vpath,
        index["vocab"]
    )

    np.savez_compressed(
        apath,
        **index["arrays"]
    )

    restored = load_index(
        vpath,
        apath
    )

    require(
        index["vocab"] == restored["vocab"]
        and all(
            np.array_equal(
                a,
                restored["arrays"][k]
            )
            for k, a in index["arrays"].items()
        ),
        "Index readback mismatch"
    )

    return restored


# ============================================================
# CONTROLLED TESTS
# ============================================================

def tests():

    index = build([
        "Alpha alpha beta",
        "alpha gamma",
        "delta"
    ])

    r = search(
        index,
        "ALPHA",
        3
    )

    expected = (
        math.log1p(
            (3 - 2 + .5) / (2 + .5)
        )
        * 2
        * 2.5
        / (
            2 + 1.5 * (.25 + .75 * 3 / 2)
        )
    )

    with tempfile.TemporaryDirectory() as d:

        vp = Path(d) / "vocab.json"

        ap = Path(d) / "test.npz"

        loaded = persist(
            index,
            vp,
            ap
        )

        copy_ok = (
            search(loaded, "ALPHA", 3) == r
        )

    bad = {
        k: v.copy()
        for k, v in index["arrays"].items()
    }

    bad["tf"][0] += 1

    rejected = False

    try:

        prepare(index["vocab"], bad)

    except RuntimeError:

        rejected = True

    checks = dict(
        casefold_and_punctuation=(
            tokens("NIST AC-2")
            == ["nist", "ac", "2"]
        ),

        unicode_normalization=(
            tokens("ＡＩ") == ["ai"]
        ),

        ranking_correct=(
            [x[0] for x in r] == [0, 1]
        ),

        analytical_score=math.isclose(
            r[0][1],
            expected,
            abs_tol=1e-12
        ),

        no_match_returns_empty=(
            search(index, "unseen") == []
        ),

        empty_query=(
            search(index, "!!!") == []
        ),

        duplicate_query_terms=(
            search(index, "alpha alpha", 3) == r
        ),

        stable_ties=(
            [
                x[0]
                for x in search(
                    build(["same", "same"]),
                    "same"
                )
            ] == [0, 1]
        ),

        zero_token_document=(
            search(
                build(["---", "alpha"]),
                "alpha"
            )[0][0] == 1
        ),

        length_normalization=(
            search(
                build(["x x filler filler", "x x"]),
                "x"
            )[0][0] == 1
        ),

        persistent_index=copy_ok,

        invalid_token_accounting_rejected=rejected
    )

    for name, value in checks.items():

        print(
            ("PASS" if value else "FAIL")
            + " - "
            + name
        )

    require(
        all(checks.values()),
        "Controlled tests failed"
    )

    return checks


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def rank_metrics(ranks):

    n = len(ranks)

    return dict(
        queries=n,

        hits_at_1=sum(
            r == 1 for r in ranks
        ),

        hits_at_5=sum(
            r > 0 for r in ranks
        ),

        hit_at_5_pct=round(
            100 * sum(r > 0 for r in ranks) / n,
            2
        ),

        mrr_at_5=round(
            sum(
                1 / r
                for r in ranks
                if r
            ) / n,
            4
        )
    )


# ============================================================
# VERIFY STEP 16 FAISS RESULTS
# ============================================================

def dense_reference(rows, probes):

    summary = read_json(
        RUN16 / "vector_database_summary.json"
    )

    require(
        summary["stage_passed"] is True
        and summary["numpy_top_k_scores_verified"] is True
        and summary["row_alignment_verified"] is True
        and summary["persistence_verified"] is True
        and summary["indexes"] == 6
        and summary["probes_per_index"] == len(probes)
        and summary["top_k"] == K
        and summary["total_indexed_vector_rows"]
        == 2 * sum(map(len, rows.values())),
        "Step 16 gate failed"
    )

    manifest = ROOT / summary["index_manifest"]

    require(
        sha(manifest) == summary["index_manifest_sha256"],
        "FAISS manifest hash mismatch"
    )

    saved = read_json(manifest)["indexes"]

    expected = {
        (m, s)
        for m in ("MiniLM", "BGE-small")
        for s in STRATEGIES
    }

    require(
        len(saved) == 6
        and {
            (m["model"], m["strategy"])
            for m in saved
        } == expected,
        "FAISS index combinations mismatch"
    )

    for item in saved:

        require(
            item["vector_rows"]
            == len(rows[item["strategy"]])

            and sha(
                ROOT / item["index_path"]
            ) == item["index_sha256"]

            and sha(
                ROOT / item["metadata_path"]
            ) == item["metadata_sha256"],

            "FAISS index or metadata hash mismatch"
        )

    lookup = {
        p["query_id"]: p
        for p in probes
    }

    hits = defaultdict(list)

    observed = defaultdict(set)

    with (
        RUN16 / "search_results.csv"
    ).open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        for r in csv.DictReader(f):

            pair = (
                r["model"],
                r["strategy"]
            )

            q = lookup[r["query_id"]]

            key = (
                *pair,
                q["query_id"]
            )

            rank = int(r["rank"])

            row = int(r["embedding_row"])

            require(
                pair in expected
                and 1 <= rank <= K
                and rank not in observed[key]
                and 0 <= row < len(rows[pair[1]]),
                "Invalid dense result"
            )

            c = rows[pair[1]][row]

            require(
                r["query"] == q["query"]

                and all(
                    r[k] == c[k]
                    for k in (
                        "chunk_id",
                        "document_id",
                        "page_id",
                        "text"
                    )
                )

                and r["exact_source_span_hit"]
                == str(s14.probe_hit(c, q)),

                "Dense result source mismatch"
            )

            observed[key].add(rank)

            if s14.probe_hit(c, q):

                hits[key].append(rank)

    require(
        set(observed) == {
            (*pair, p["query_id"])
            for pair in expected
            for p in probes
        }

        and all(
            v == set(range(1, K + 1))
            for v in observed.values()
        ),

        "Incomplete dense search results"
    )

    ranks = {
        key: min(hits[key], default=0)
        for key in observed
    }

    comparisons = []

    for m in summary["index_metrics"]:

        pair = (
            m["model"],
            m["strategy"]
        )

        calculated = rank_metrics([
            ranks[(*pair, p["query_id"])]
            for p in probes
        ])

        require(
            all(
                m[k] == v
                for k, v in calculated.items()
            ),
            "Dense metrics mismatch"
        )

        comparisons.append(
            dict(
                method=m["model"],
                strategy=m["strategy"],
                chunk_rows=m["vector_rows"],
                **calculated,
                median_ms=m["median_search_ms"],
                p95_ms=m["p95_search_ms"],
                timing_scope="FAISS index search only"
            )
        )

    require(
        len(comparisons) == 6
        and {
            (x["method"], x["strategy"])
            for x in comparisons
        } == expected,
        "Missing dense metric rows"
    )

    return ranks, comparisons


# ============================================================
# BM25 EVALUATION
# ============================================================

def evaluate(index, rows, probes, strategy):

    ranks = []
    details = []
    times = []

    search(
        index,
        probes[0]["query"]
    )

    for q in probes:

        results = search(
            index,
            q["query"]
        )

        first = 0

        for rank, (row, score) in enumerate(
            results,
            1
        ):

            c = rows[row]

            hit = s14.probe_hit(c, q)

            if hit and first == 0:

                first = rank

            details.append(
                dict(
                    strategy=strategy,
                    query_id=q["query_id"],
                    query=q["query"],
                    rank=rank,
                    index_row=row,
                    chunk_id=c["chunk_id"],
                    document_id=c["document_id"],
                    title=c["title"],
                    page_id=c["page_id"],
                    page_number=c["page_number"],
                    source_url=c["source_url"],
                    start_line=c["start_line"],
                    end_line=c["end_line"],
                    bm25_score=round(score, 8),
                    exact_source_span_hit=hit,
                    text=c["text"]
                )
            )

        ranks.append(first)

    for _ in range(5):

        for q in probes:

            t = time.perf_counter_ns()

            search(
                index,
                q["query"]
            )

            times.append(
                (time.perf_counter_ns() - t) / 1e6
            )

    m = dict(
        method="BM25",
        strategy=strategy,
        chunk_rows=len(rows),
        **rank_metrics(ranks),

        median_ms=round(
            float(np.median(times)),
            6
        ),

        p95_ms=round(
            float(np.percentile(times, 95)),
            6
        ),

        timing_scope="BM25 query tokenization plus search"
    )

    return m, details, ranks


# ============================================================
# HTML DASHBOARD
# ============================================================

def dashboard(out, comparisons, details, stats):

    esc = lambda x: html.escape(
        str(x),
        quote=True
    )

    def table(rows):

        keys = list(rows[0])

        return (
            "<div class='scroll'><table><tr>"

            + "".join(
                "<th>"
                + esc(k.replace("_", " ").title())
                + "</th>"
                for k in keys
            )

            + "</tr>"

            + "".join(
                "<tr>"
                + "".join(
                    "<td>"
                    + esc(r[k])
                    + "</td>"
                    for k in keys
                )
                + "</tr>"
                for r in rows
            )

            + "</table></div>"
        )

    data = json.dumps(
        details,
        ensure_ascii=True
    ).replace("<", "\\u003c")

    page = """
<!doctype html>
<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
content="width=device-width,initial-scale=1">

<title>DocuMind AI | BM25 Keyword Search</title>

<style>

body {
    background: #121824;
    color: #e5eef8;
    font: 15px system-ui;
    max-width: 1450px;
    margin: auto;
    padding: 28px;
}

h1, h2, a {
    color: #62cfe9;
}

.scroll {
    overflow: auto;
}

table {
    border-collapse: collapse;
    width: 100%;
    background: #202b3b;
}

td, th {
    padding: 10px;
    text-align: left;
    border-bottom: 1px solid #425467;
}

select {
    padding: 9px;
    margin: 8px;
    background: #202b3b;
    color: white;
    border: 1px solid #52657b;
}

article {
    background: #202b3b;
    border-radius: 8px;
    padding: 18px;
    margin: 12px 0;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    font: 14px system-ui;
}

</style>

</head>

<body>

<h1>DOCUMIND AI | BM25 Keyword Search</h1>

<p>
Same copied-source probes.
Not held-out accuracy.
BM25 and FAISS latency scopes differ.
</p>

<p>

<a href="bm25_index_metrics.csv">
Index metrics
</a> |

<a href="retrieval_comparison.csv">
Comparison
</a> |

<a href="paired_probe_metrics.csv">
Paired probes
</a> |

<a href="bm25_search_results.csv">
Search results
</a> |

<a href="bm25_summary.json">
Summary
</a>

</p>

<h2>Index statistics</h2>

"""

    page += (
        table(stats)
        + "<h2>BM25 vs FAISS</h2>"
        + table(comparisons)
    )

    page += """

<h2>Retrieved passages</h2>

<label>
Strategy
<select id="strategy"></select>
</label>

<label>
Probe
<select id="probe"></select>
</label>

<p id="question"></p>

<div id="results"></div>

<script>

const data =
""" + data + """;

const s = document.getElementById("strategy");
const q = document.getElementById("probe");

for (
    const [el, key] of [
        [s, "strategy"],
        [q, "query_id"]
    ]
) {

    for (
        const v of [...new Set(data.map(r => r[key]))]
    ) {

        const o = document.createElement("option");

        o.value = v;

        o.textContent = v;

        el.append(o);

    }

    el.addEventListener("change", render);

}

function render() {

    const rows = data.filter(
        r => r.strategy === s.value
        && r.query_id === q.value
    );

    document.getElementById("question").textContent =
        rows.length
        ? rows[0].query
        : "No matches";

    const dest = document.getElementById("results");

    dest.replaceChildren();

    for (const r of rows) {

        const a = document.createElement("article");

        const h = document.createElement("h3");

        const p = document.createElement("p");

        const t = document.createElement("pre");

        h.textContent =
            "Rank " + r.rank
            + " | " + r.document_id
            + " | PDF page " + r.page_number;

        p.textContent =
            r.title
            + " | " + r.chunk_id
            + " | BM25 " + r.bm25_score
            + " | Source hit: " + r.exact_source_span_hit
            + " | " + r.source_url;

        t.textContent = r.text;

        a.append(h, p, t);

        dest.append(a);

    }

}

render();

</script>

</body>
</html>

"""

    (
        out / "bm25_dashboard.html"
    ).write_text(
        page,
        encoding="utf-8"
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    started = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 17 - BM25 KEYWORD SEARCH")
    print("=" * 60)

    checks = tests()

    print("\nVerifying original chunk artifacts...")

    rows, upstream = s14.load_chunks()

    require(
        set(rows) == set(STRATEGIES),
        "Chunk strategy mismatch"
    )

    probes = s14.make_probes(
        rows["fixed_words"]
    )

    print("\nVerifying Step 16 FAISS reference...")

    dense_ranks, comparisons = dense_reference(
        rows,
        probes
    )

    run = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    out = OUTPUT / run

    store = ROOT / "data/indexes/bm25" / run

    out.mkdir(parents=True)

    store.mkdir(parents=True)

    stats = []
    details = []
    pairs = []
    entries = []

    for strategy in STRATEGIES:

        cs = rows[strategy]

        print(
            "Building BM25 index:",
            strategy,
            flush=True
        )

        t = time.perf_counter()

        index = build([
            c["text"]
            for c in cs
        ])

        build_seconds = round(
            time.perf_counter() - t,
            4
        )

        vp = store / f"{strategy}_vocab.json"

        ap = store / f"{strategy}_postings.npz"

        loaded = persist(
            index,
            vp,
            ap
        )

        require(
            loaded["n"] == len(cs),
            "Index row count mismatch"
        )

        for q in probes:

            require(
                search(index, q["query"])
                == search(loaded, q["query"]),
                "Reloaded search mismatch"
            )

        m, dr, ranks = evaluate(
            loaded,
            cs,
            probes,
            strategy
        )

        comparisons.append(m)

        details.extend(dr)

        stats.append(
            dict(
                strategy=strategy,

                chunk_rows=len(cs),

                vocabulary_terms=len(
                    index["vocab"]
                ),

                total_tokens=int(
                    index["arrays"]["lengths"].sum()
                ),

                empty_token_rows=int(
                    (
                        index["arrays"]["lengths"] == 0
                    ).sum()
                ),

                postings=len(
                    index["arrays"]["ids"]
                ),

                mean_tokens=round(
                    index["avgdl"],
                    4
                ),

                index_mib=round(
                    (
                        vp.stat().st_size
                        + ap.stat().st_size
                    ) / 1024**2,
                    4
                ),

                build_seconds=build_seconds,

                persistence_verified=True
            )
        )

        for q, rank in zip(probes, ranks):

            pairs.append(
                dict(
                    strategy=strategy,

                    query_id=q["query_id"],

                    bm25_rank_at_5=rank,

                    minilm_rank_at_5=dense_ranks[
                        (
                            "MiniLM",
                            strategy,
                            q["query_id"]
                        )
                    ],

                    bge_rank_at_5=dense_ranks[
                        (
                            "BGE-small",
                            strategy,
                            q["query_id"]
                        )
                    ]
                )
            )

        source = s13.FILES[strategy]

        entries.append(
            dict(
                strategy=strategy,

                chunk_rows=len(cs),

                row_mapping="zero-based JSONL row",

                metadata_path=relative(source),

                metadata_sha256=sha(source),

                vocabulary_path=relative(vp),

                vocabulary_sha256=sha(vp),

                postings_path=relative(ap),

                postings_sha256=sha(ap)
            )
        )

        del index, loaded

    manifest = store / "bm25_manifest.json"

    write_json(
        manifest,
        dict(
            project="DocuMind AI",
            step=17,
            k1=K1,
            b=B,
            tokenizer=(
                "NFKC casefold; Unicode alphanumeric; "
                "split punctuation; unique query terms"
            ),
            indexes=entries
        )
    )

    s13.csv_out(
        out / "bm25_index_metrics.csv",
        stats
    )

    s13.csv_out(
        out / "retrieval_comparison.csv",
        comparisons
    )

    s13.csv_out(
        out / "paired_probe_metrics.csv",
        pairs
    )

    s13.csv_out(
        out / "bm25_search_results.csv",
        details
    )

    dashboard(
        out,
        comparisons,
        details,
        stats
    )

    summary = dict(
        project="DocuMind AI",

        step=17,

        documents=upstream["documents"],

        algorithm="BM25 Okapi",

        k1=K1,

        b=B,

        indexes=3,

        total_indexed_chunks=sum(
            map(len, rows.values())
        ),

        probes_per_strategy=len(probes),

        top_k=K,

        search_results=len(details),

        paired_probe_rows=len(pairs),

        index_manifest=relative(manifest),

        index_manifest_sha256=sha(manifest),

        index_metrics=stats,

        retrieval_comparison=comparisons,

        controlled_tests=checks,

        faiss_reference_reverified=True,

        persistence_verified=True,

        token_accounting_verified=True,

        stage_passed=True,

        independent_retrieval_evaluated=False,

        final_strategy_selected=False,

        final_model_selected=False,

        ocr_retrieval_enabled=False,

        table_cell_retrieval_enabled=False,

        scope=(
            "Copied-source diagnostics; scores not comparable "
            "across BM25 and cosine; latency scopes differ."
        ),

        processing_seconds=round(
            time.perf_counter() - started,
            2
        )
    )

    write_json(
        out / "bm25_summary.json",
        summary
    )

    print("\n" + "=" * 60)

    print("STEP 17 BM25 KEYWORD SEARCH SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nIndexes saved:", store)

    print("Outputs saved:", out)

    print("STEP 17 EXECUTION FINISHED")


# ============================================================
# SEARCH USING SAVED BM25 INDEX
# ============================================================

def interactive_query(query, strategy, k):

    require(
        1 <= k <= 20,
        "Choose top-k from 1 to 20"
    )

    candidates = sorted(
        OUTPUT.glob("run_*/bm25_summary.json"),
        reverse=True
    )

    require(
        bool(candidates),
        "No completed BM25 run; run Step 17 first"
    )

    summary = read_json(
        candidates[0]
    )

    require(
        summary["stage_passed"] is True,
        "BM25 gate failed"
    )

    mp = ROOT / summary["index_manifest"]

    require(
        sha(mp) == summary["index_manifest_sha256"],
        "Manifest hash mismatch"
    )

    manifest = read_json(mp)

    require(
        manifest["k1"] == K1
        and manifest["b"] == B,
        "BM25 parameter mismatch"
    )

    entry = next(
        x
        for x in manifest["indexes"]
        if x["strategy"] == strategy
    )

    for name in (
        "metadata",
        "vocabulary",
        "postings"
    ):

        require(
            sha(
                ROOT / entry[name + "_path"]
            ) == entry[name + "_sha256"],
            name + " hash mismatch"
        )

    rows = s13.fixed.read_jsonl(
        ROOT / entry["metadata_path"]
    )

    index = load_index(
        ROOT / entry["vocabulary_path"],
        ROOT / entry["postings_path"]
    )

    require(
        index["n"] == len(rows) == entry["chunk_rows"],
        "Metadata row mismatch"
    )

    results = search(
        index,
        query,
        k
    )

    print(
        "Query:",
        query,
        "| Strategy:",
        strategy
    )

    if not results:

        print("No keyword matches.")

    for rank, (row, score) in enumerate(
        results,
        1
    ):

        c = rows[row]

        print(
            "\n",
            rank,
            c["document_id"],
            "PDF page",
            c["page_number"],
            "| BM25",
            round(score, 6)
        )

        print(
            c["title"],
            "|",
            c["chunk_id"]
        )

        print(c["source_url"])

        print(c["text"])


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--self-test",
        action="store_true"
    )

    group.add_argument(
        "--query"
    )

    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="fixed_words"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            tests()

            print("\nALL CONTROLLED TESTS PASSED")

        elif args.query is not None:

            interactive_query(
                args.query,
                args.strategy,
                args.top_k
            )

        else:

            main()

    except Exception as exc:

        print(
            "STEP 17 STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)