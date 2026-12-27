import argparse
import html
import json
import shutil
import sys
import tempfile
import time

from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

import step15_embedding_model_comparison as s15


s14 = s15.s14
s13 = s15.s13
require = s15.require

ROOT = Path(__file__).resolve().parents[1]

RUN14 = ROOT / "outputs/text_embeddings/run_20261224_191111_713336"

RUN15 = ROOT / "outputs/embedding_model_comparison/run_20261225_150535_146598"

DIM = 384
K = 5
ATOL = 2e-5

STRATEGIES = (
    "fixed_words",
    "recursive_words",
    "structure_aware_words"
)


# ============================================================
# ARTIFACT UTILITIES
# ============================================================

def sha(path):
    return s13.file_hash(path)


def rel(path):
    return path.resolve().relative_to(
        ROOT.resolve()
    ).as_posix()


def write_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=True,
            allow_nan=False
        ),
        encoding="utf-8"
    )


# ============================================================
# FAISS INDEX PERSISTENCE
# ============================================================

def persist_index(a, path):

    n, dim = a.shape

    index = faiss.IndexFlatIP(dim)

    t = time.perf_counter()

    index.add(
        np.ascontiguousarray(a)
    )

    add_ms = (time.perf_counter() - t) * 1000

    faiss.write_index(
        index,
        str(path)
    )

    t = time.perf_counter()

    loaded = faiss.read_index(
        str(path)
    )

    load_ms = (time.perf_counter() - t) * 1000

    require(
        loaded.d == dim
        and loaded.ntotal == n
        and loaded.metric_type == faiss.METRIC_INNER_PRODUCT
        and loaded.is_trained,
        "Index readback mismatch"
    )

    for start in range(0, n, 1024):

        block = a[start:start + 1024]

        restored = loaded.reconstruct_n(
            start,
            len(block)
        )

        require(
            np.array_equal(restored, block),
            "Reconstructed vector mismatch"
        )

    return loaded, add_ms, load_ms


# ============================================================
# SEARCH VERIFICATION
# ============================================================

def verify_search(a, q, scores, ids, k):

    ref = a @ q

    top = np.argsort(
        -ref,
        kind="stable"
    )[:k]

    ids = np.asarray(ids)
    scores = np.asarray(scores)

    require(
        ids.shape == (k,)
        and scores.shape == (k,),
        "Unexpected search result shape"
    )

    require(
        np.all((ids >= 0) & (ids < len(a)))
        and len(set(ids.tolist())) == k,
        "Invalid result IDs"
    )

    require(
        np.isfinite(scores).all(),
        "Nonfinite search scores"
    )

    require(
        np.all(scores[:-1] >= scores[1:] - ATOL),
        "Scores are not descending"
    )

    require(
        np.allclose(
            scores,
            ref[ids],
            atol=ATOL,
            rtol=0
        ),
        "Returned score does not match source vector"
    )

    require(
        np.allclose(
            scores,
            ref[top],
            atol=ATOL,
            rtol=0
        ),
        "Top-k scores disagree with exhaustive NumPy search"
    )

    ordered = bool(
        np.array_equal(ids, top)
    )

    same_set = bool(
        set(ids.tolist()) == set(top.tolist())
    )

    error = float(
        np.max(np.abs(scores - ref[ids]))
    )

    return ordered, same_set, error


# ============================================================
# CONTROLLED TESTS
# ============================================================

def tests():

    a = np.array(
        [
            [1, 0],
            [0, 1],
            [-1, 0],
            [0, 1]
        ],
        dtype=np.float32
    )

    q = np.array(
        [1, 0],
        dtype=np.float32
    )

    with tempfile.TemporaryDirectory() as folder:

        index, _, _ = persist_index(
            a,
            Path(folder) / "test.faiss"
        )

        d, i = index.search(
            q[None, :],
            2
        )

        verify_search(
            a,
            q,
            d[0],
            i[0],
            2
        )

        tied = verify_search(
            a,
            q,
            [1., 0.],
            [0, 3],
            2
        )

        rejected = {}

        invalid_examples = [
            (
                "wrong_top_k_rejected",
                [1., -1.],
                [0, 2]
            ),
            (
                "wrong_score_rejected",
                [1., .5],
                [0, 1]
            ),
            (
                "duplicate_id_rejected",
                [1., 1.],
                [0, 0]
            ),
            (
                "invalid_id_rejected",
                [1., 0.],
                [0, -1]
            )
        ]

        for name, scores, ids in invalid_examples:

            try:

                verify_search(
                    a,
                    q,
                    scores,
                    ids,
                    2
                )

                rejected[name] = False

            except RuntimeError:

                rejected[name] = True

        checks = dict(
            persistent_index=index.ntotal == 4,
            dimension_verified=index.d == 2,
            exact_vector_reconstruction=bool(
                np.array_equal(
                    index.reconstruct_n(0, 4),
                    a
                )
            ),
            nearest_neighbor_correct=int(i[0, 0]) == 0,
            tied_neighbor_accepted=not tied[0] and not tied[1],
            **rejected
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
# VERIFY EXISTING EMBEDDINGS
# ============================================================

def load_model_artifacts(run, summary, rows, probes):

    require(
        summary["stage_passed"] is True
        and summary["row_alignment_verified"] is True
        and summary["no_silent_token_truncation"] is True
        and summary["dimension"] == DIM
        and summary["ocr_retrieval_enabled"] is False
        and summary["table_cell_retrieval_enabled"] is False,
        "Upstream embedding gate failed"
    )

    require(
        summary["total_vector_rows"] ==
        sum(map(len, rows.values())),
        "Upstream total row count mismatch"
    )

    limit = summary["max_input_tokens"]

    expected = {
        m["strategy"]: m
        for m in summary["strategy_metrics"]
    }

    require(
        set(expected) == set(STRATEGIES),
        "Unexpected strategies"
    )

    qpath = run / "query_embeddings.npy"
    qmeta = run / "query_metadata.jsonl"

    qv = np.load(
        qpath,
        allow_pickle=False
    )

    qr = s15.read_jsonl(qmeta)

    require(
        len(qr) == len(probes) == summary["query_vectors"],
        "Query count mismatch"
    )

    s14.check_vectors(
        qv,
        len(probes),
        DIM
    )

    for i, (q, p) in enumerate(zip(qr, probes)):

        require(
            all(q.get(key) == value for key, value in p.items())
            and q["embedding_row"] == i
            and 1 <= q["max_piece_tokens"] <= limit
            and q["embedding_piece_count"] >= 1,
            "Probe metadata mismatch"
        )

    arrays = {}
    metadata = {}

    for strategy in STRATEGIES:

        vp = run / f"{strategy}_embeddings.npy"
        mp = run / f"{strategy}_metadata.jsonl"

        m = expected[strategy]

        require(
            sha(vp) == m["vector_sha256"]
            and sha(mp) == m["metadata_sha256"],
            "Embedding artifact hash mismatch: " + strategy
        )

        a = np.load(
            vp,
            allow_pickle=False
        )

        meta = s15.read_jsonl(mp)

        s14.check_vectors(
            a,
            len(rows[strategy]),
            DIM
        )

        s15.verify_metadata(
            rows[strategy],
            meta,
            limit
        )

        require(
            m["vector_rows"] == len(meta),
            "Row count mismatch"
        )

        arrays[strategy] = a
        metadata[strategy] = meta

    _, replay = s14.smoke(
        rows,
        arrays,
        probes,
        qv
    )

    require(
        replay == summary["smoke_metrics"],
        "Saved NumPy diagnostic could not be reproduced"
    )

    replay_metrics = {
        m["strategy"]: m
        for m in replay
    }

    return arrays, metadata, qv, replay_metrics


# ============================================================
# FAISS RETRIEVAL AND LATENCY BENCHMARK
# ============================================================

def evaluate(
    index,
    a,
    qv,
    probes,
    meta,
    model,
    strategy
):

    k = min(K, len(a))

    d, ids = index.search(
        qv,
        k
    )

    details = []
    ranks = []

    order_matches = 0
    set_matches = 0
    errors = []

    for n, q in enumerate(probes):

        ordered, same_set, err = verify_search(
            a,
            qv[n],
            d[n],
            ids[n],
            k
        )

        order_matches += ordered
        set_matches += same_set

        errors.append(err)

        first = 0

        for rank, (score, row) in enumerate(
            zip(d[n], ids[n]),
            1
        ):

            row = int(row)

            c = meta[row]

            require(
                c["embedding_row"] == row,
                "Index-to-metadata mismatch"
            )

            hit = s14.probe_hit(c, q)

            if hit and first == 0:

                first = rank

            details.append(
                dict(
                    model=model,
                    strategy=strategy,
                    query_id=q["query_id"],
                    query=q["query"],
                    rank=rank,
                    embedding_row=row,
                    chunk_id=c["chunk_id"],
                    document_id=c["document_id"],
                    title=c["title"],
                    page_id=c["page_id"],
                    page_number=c["page_number"],
                    source_url=c["source_url"],
                    start_line=c["start_line"],
                    end_line=c["end_line"],
                    cosine_score=round(float(score), 6),
                    exact_source_span_hit=hit,
                    text=c["text"]
                )
            )

        ranks.append(first)

    # Warm-up outside measured search runs.

    index.search(qv[:1], k)

    times = []

    for _ in range(5):

        for n in range(len(qv)):

            t = time.perf_counter_ns()

            index.search(
                qv[n:n + 1],
                k
            )

            elapsed = (
                time.perf_counter_ns() - t
            ) / 1e6

            times.append(elapsed)

    metrics = dict(
        model=model,
        strategy=strategy,
        vector_rows=len(a),
        dimension=a.shape[1],
        queries=len(probes),
        top_k=k,
        numpy_score_verified_queries=len(probes),
        same_rank_order_queries=order_matches,
        same_top_k_set_queries=set_matches,
        max_score_error=float(max(errors)),
        hits_at_1=sum(r == 1 for r in ranks),
        hits_at_5=sum(r > 0 for r in ranks),
        hit_at_5_pct=round(
            100 * sum(r > 0 for r in ranks) / len(ranks),
            2
        ),
        mrr_at_5=round(
            sum(1 / r for r in ranks if r) / len(ranks),
            4
        ),
        latency_samples=len(times),
        median_search_ms=round(
            float(np.median(times)),
            6
        ),
        p95_search_ms=round(
            float(np.percentile(times, 95)),
            6
        )
    )

    return metrics, details


# ============================================================
# INTERACTIVE HTML DASHBOARD
# ============================================================

def dashboard(out, metrics, details, total):

    esc = lambda x: html.escape(
        str(x),
        quote=True
    )

    keys = list(metrics[0])

    table = "<table><thead><tr>"

    table += "".join(
        "<th>"
        + esc(k.replace("_", " ").title())
        + "</th>"
        for k in keys
    )

    table += "</tr></thead><tbody>"

    for r in metrics:

        table += "<tr>"

        table += "".join(
            "<td>" + esc(r[k]) + "</td>"
            for k in keys
        )

        table += "</tr>"

    table += "</tbody></table>"

    data = json.dumps(
        details,
        ensure_ascii=True
    ).replace("<", "\\u003c")

    page = """
<!DOCTYPE html>
<html lang="en">
<head>

<meta charset="utf-8">

<meta name="viewport"
content="width=device-width, initial-scale=1">

<title>DocuMind AI | FAISS Vector Database</title>

<style>

body {
    background: #121824;
    color: #e5eef8;
    font: 15px system-ui;
    max-width: 1400px;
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

th, td {
    padding: 10px;
    text-align: left;
    border-bottom: 1px solid #425467;
}

select {
    background: #202b3b;
    color: white;
    padding: 9px;
    margin: 5px;
    border: 1px solid #52657b;
}

article {
    background: #202b3b;
    padding: 18px;
    margin: 12px 0;
    border-radius: 8px;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    font: 14px system-ui;
}

</style>

</head>

<body>

<h1>DOCUMIND AI | FAISS Vector Database</h1>

<p>
Persistent exact cosine indexes.
The probes are copied-source diagnostics,
not independent question-answering evaluation.
</p>

<p>
<a href="index_metrics.csv">Index metrics</a> |
<a href="search_results.csv">Search results</a> |
<a href="vector_database_summary.json">Summary</a>
</p>

<h2>Index verification and benchmark</h2>

"""

    page += (
        f"<p>{len(metrics)} indexes | "
        f"{total:,} vector rows</p>"
    )

    page += (
        "<div class='scroll'>"
        + table
        + "</div>"
    )

    page += """
<h2>Retrieved document evidence candidates</h2>

<label>
Model
<select id="model"></select>
</label>

<label>
Strategy
<select id="strategy"></select>
</label>

<label>
Probe
<select id="probe"></select>
</label>

<p id="query"></p>

<div id="results"></div>

<script>

const data =
""" + data + """;

const m = document.getElementById('model');
const s = document.getElementById('strategy');
const q = document.getElementById('probe');

for (
    const [el, key] of [
        [m, 'model'],
        [s, 'strategy'],
        [q, 'query_id']
    ]
) {

    for (
        const v of [...new Set(data.map(r => r[key]))]
    ) {

        const opt = document.createElement('option');

        opt.value = v;
        opt.textContent = v;

        el.append(opt);

    }

    el.addEventListener('change', render);

}

function render() {

    const rows = data.filter(
        r => r.model === m.value
        && r.strategy === s.value
        && r.query_id === q.value
    );

    document.getElementById('query').textContent =
        rows.length
        ? 'Query: ' + rows[0].query
        : 'No results';

    const results = document.getElementById('results');

    results.replaceChildren();

    for (const r of rows) {

        const card = document.createElement('article');

        const heading = document.createElement('h3');

        heading.textContent =
            'Rank ' + r.rank
            + ' | ' + r.document_id
            + ' | PDF page ' + r.page_number;

        const info = document.createElement('p');

        info.textContent =
            r.title
            + ' | ' + r.chunk_id
            + ' | cosine ' + r.cosine_score
            + ' | Exact source-span hit: '
            + r.exact_source_span_hit;

        const source = document.createElement('p');

        source.textContent = 'Source: ' + r.source_url;

        const text = document.createElement('pre');

        text.textContent = r.text;

        card.append(heading, info, source, text);

        results.append(card);

    }

}

render();

</script>

</body>
</html>
"""

    (
        out / "vector_database_dashboard.html"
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
    print("STEP 16 - FAISS VECTOR DATABASE")
    print("=" * 60)

    faiss.omp_set_num_threads(1)

    print("\nCONTROLLED TESTS")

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

    base = s15.read_json(
        RUN14 / "embedding_summary.json"
    )

    bge = s15.read_json(
        RUN15 / "model_comparison_summary.json"
    )

    require(
        base["model_id"] == s14.MODEL_ID
        and base["model_revision"] == s14.REVISION
        and base["max_input_tokens"] == 256
        and bge["model_id"] == s15.MODEL_ID
        and bge["model_revision"] == s15.REVISION
        and bge["max_input_tokens"] == 512
        and bge["baseline_model_id"] == base["model_id"]
        and Path(bge["baseline_run"]).resolve() == RUN14.resolve()
        and bge["baseline_reverified"] is True
        and bge["query_prefix"] == "",
        "Model comparison provenance mismatch"
    )

    require(
        len(probes) == upstream["documents"],
        "Probe count mismatch"
    )

    run = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    out = ROOT / "outputs/vector_database" / run

    store = ROOT / "data/indexes/faiss" / run

    out.mkdir(parents=True)
    store.mkdir(parents=True)

    metrics = []
    details = []
    manifest = []

    model_configs = [
        (
            "MiniLM",
            "minilm",
            RUN14,
            base
        ),
        (
            "BGE-small",
            "bge_small",
            RUN15,
            bge
        )
    ]

    for name, slug, input_run, summary in model_configs:

        print("\nVerifying " + name + " artifacts...")

        model_path = Path(
            summary["model_snapshot_path"]
        )

        require(
            sha(model_path / "model.safetensors")
            == summary["model_weights_sha256"],
            "Model weights mismatch"
        )

        arrays, metadata, qv, replay = load_model_artifacts(
            input_run,
            summary,
            rows,
            probes
        )

        expected = {
            m["strategy"]: m
            for m in summary["strategy_metrics"]
        }

        for strategy in STRATEGIES:

            print(
                "Indexing",
                name,
                strategy,
                flush=True
            )

            a = arrays[strategy]
            meta = metadata[strategy]

            ip = store / f"{slug}_{strategy}.faiss"

            mp = store / f"{slug}_{strategy}_metadata.jsonl"

            shutil.copyfile(
                input_run / f"{strategy}_metadata.jsonl",
                mp
            )

            require(
                sha(mp) == expected[strategy]["metadata_sha256"],
                "Copied metadata hash mismatch"
            )

            index, add_ms, load_ms = persist_index(
                a,
                ip
            )

            result, retrieved = evaluate(
                index,
                a,
                qv,
                probes,
                meta,
                name,
                strategy
            )

            result.update(
                numpy_hits_at_5=replay[strategy]["source_hits_at_5"],
                index_mib=round(
                    ip.stat().st_size / 1024**2,
                    3
                ),
                add_ms=round(add_ms, 3),
                reload_ms=round(load_ms, 3),
                persistence_verified=True
            )

            metrics.append(result)

            details.extend(retrieved)

            manifest.append(
                dict(
                    index_id=f"{slug}_{strategy}",
                    model=name,
                    model_id=summary["model_id"],
                    model_revision=summary["model_revision"],
                    model_snapshot_path=rel(model_path),
                    model_weights_sha256=summary["model_weights_sha256"],
                    max_input_tokens=summary["max_input_tokens"],
                    split_policy=summary["split_policy"],
                    query_prefix="",
                    strategy=strategy,
                    dimension=DIM,
                    vector_rows=len(a),
                    metric="normalized_inner_product",
                    index_type="IndexFlatIP",
                    index_path=rel(ip),
                    index_sha256=sha(ip),
                    metadata_path=rel(mp),
                    metadata_sha256=sha(mp),
                    source_vector_path=rel(
                        input_run / f"{strategy}_embeddings.npy"
                    ),
                    source_vector_sha256=expected[strategy]["vector_sha256"],
                    query_vector_path=rel(
                        input_run / "query_embeddings.npy"
                    ),
                    query_vector_sha256=sha(
                        input_run / "query_embeddings.npy"
                    ),
                    query_metadata_path=rel(
                        input_run / "query_metadata.jsonl"
                    ),
                    query_metadata_sha256=sha(
                        input_run / "query_metadata.jsonl"
                    )
                )
            )

            del index

        del arrays, metadata, qv

    total = sum(
        r["vector_rows"]
        for r in manifest
    )

    require(
        len(manifest) == 6
        and total == 2 * sum(map(len, rows.values())),
        "Incomplete index collection"
    )

    require(
        len(details) == 6 * len(probes) * K,
        "Incomplete search results"
    )

    manifest_path = store / "index_manifest.json"

    write_json(
        manifest_path,
        dict(
            project="DocuMind AI",
            step=16,
            indexes=manifest
        )
    )

    s13.csv_out(
        out / "index_metrics.csv",
        metrics
    )

    s13.csv_out(
        out / "search_results.csv",
        details
    )

    dashboard(
        out,
        metrics,
        details,
        total
    )

    summary = dict(
        project="DocuMind AI",
        step=16,
        documents=upstream["documents"],
        models=2,
        strategies=3,
        indexes=6,
        total_indexed_vector_rows=total,
        dimension=DIM,
        index_type="IndexFlatIP",
        normalized_vectors=True,
        faiss_version=faiss.__version__,
        numpy_version=np.__version__,
        faiss_threads=1,
        top_k=K,
        probes_per_index=len(probes),
        search_results=len(details),
        index_manifest=rel(manifest_path),
        index_manifest_sha256=sha(manifest_path),
        index_metrics=metrics,
        controlled_tests=checks,
        upstream_artifacts_reverified=True,
        row_alignment_verified=True,
        reconstructed_vectors_verified=True,
        persistence_verified=True,
        numpy_top_k_scores_verified=True,
        stage_passed=True,
        independent_retrieval_evaluated=False,
        final_model_selected=False,
        final_strategy_selected=False,
        ocr_retrieval_enabled=False,
        table_cell_retrieval_enabled=False,
        scope=(
            "Exact index search against NumPy with tolerance "
            "for tied scores. Probe hit metrics can differ "
            "with tie ordering. Latency excludes encoding, "
            "metadata loading and model loading."
        ),
        processing_seconds=round(
            time.perf_counter() - started,
            2
        )
    )

    write_json(
        out / "vector_database_summary.json",
        summary
    )

    print("\n" + "=" * 60)

    print("STEP 16 VECTOR DATABASE SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nIndexes saved:", store)

    print("Outputs saved:", out)

    print("STEP 16 EXECUTION FINISHED")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            faiss.omp_set_num_threads(1)

            tests()

            print("\nALL CONTROLLED TESTS PASSED")

        else:

            main()

    except Exception as exc:

        print(
            "STEP 16 STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)