import argparse
import gc
import html
import importlib.metadata as md
import json
import os
import sys
import time

from datetime import datetime
from pathlib import Path

import numpy as np

import step14_text_embeddings as s14


s13 = s14.step13
require = s14.require

ROOT = Path(__file__).resolve().parents[1]

RUN14 = (
    ROOT
    / "outputs"
    / "text_embeddings"
    / "run_20261224_191111_713336"
)

MODEL_ID = "BAAI/bge-small-en-v1.5"

REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"

DIM = 384
LIMIT = 512
BATCH = 16
SEED = 42


# ============================================================
# INPUT UTILITIES
# ============================================================

def read_json(path):
    return s13.fixed.read_json(path)


def read_jsonl(path):
    return s13.fixed.read_jsonl(path)


def verify_metadata(original, meta, limit):

    require(
        len(original) == len(meta),
        "Metadata count mismatch",
    )

    for i, (c, m) in enumerate(zip(original, meta)):

        require(
            all(
                m.get(k) == v
                for k, v in c.items()
            ),
            "Source metadata or order mismatch",
        )

        require(
            m["embedding_row"] == i
            and m["text_sha256"]
            == s14.text_hash(c["text"]),
            "Embedding row mismatch",
        )

        require(
            1 <= m["max_piece_tokens"] <= limit
            and m["embedding_piece_count"] >= 1,
            "Invalid token metadata",
        )


# ============================================================
# VALIDATE SAVED MINILM BASELINE
# ============================================================

def load_baseline(run, rows, baseline):

    require(
        baseline["stage_passed"] is True
        and baseline["row_alignment_verified"] is True
        and baseline["no_silent_token_truncation"] is True
        and baseline["model_id"] == s14.MODEL_ID
        and baseline["model_revision"] == s14.REVISION
        and baseline["dimension"] == DIM
        and baseline["max_input_tokens"] == 256,
        "Step 14 gate failed",
    )

    expected = {
        m["strategy"]: m
        for m in baseline["strategy_metrics"]
    }

    require(
        set(expected) == set(rows),
        "Baseline strategies mismatch",
    )

    arrays = {}

    for strategy, cs in rows.items():

        vp = run / f"{strategy}_embeddings.npy"
        mp = run / f"{strategy}_metadata.jsonl"

        m = expected[strategy]

        require(
            s13.file_hash(vp) == m["vector_sha256"]
            and s13.file_hash(mp) == m["metadata_sha256"],
            "Baseline artifact hash mismatch",
        )

        a = np.load(
            vp,
            allow_pickle=False,
        )

        s14.check_vectors(a, len(cs), DIM)

        verify_metadata(
            cs,
            read_jsonl(mp),
            256,
        )

        require(
            m["vector_rows"] == len(cs),
            "Baseline vector count mismatch",
        )

        arrays[strategy] = a

    probes = read_jsonl(
        run / "query_metadata.jsonl"
    )

    fresh = s14.make_probes(
        rows["fixed_words"]
    )

    require(
        len(probes)
        == len(fresh)
        == baseline["query_vectors"],
        "Query count mismatch",
    )

    for i, (q, new) in enumerate(zip(probes, fresh)):

        require(
            all(
                q.get(k) == v
                for k, v in new.items()
            )
            and q["embedding_row"] == i,
            "Baseline probe mismatch",
        )

        require(
            1 <= q["max_piece_tokens"] <= 256,
            "Baseline query token limit",
        )

    qv = np.load(
        run / "query_embeddings.npy",
        allow_pickle=False,
    )

    s14.check_vectors(
        qv,
        len(probes),
        DIM,
    )

    detail, metrics = s14.smoke(
        rows,
        arrays,
        probes,
        qv,
    )

    require(
        metrics == baseline["smoke_metrics"],
        "Baseline retrieval result mismatch",
    )

    return probes, detail, metrics


# ============================================================
# PAIRED QUERY COMPARISON
# ============================================================

def hit_ranks(detail):

    result = {}

    for r in detail:

        key = (
            r["strategy"],
            r["query_id"],
        )

        result.setdefault(key, 0)

        if r["exact_source_span_hit"]:

            rank = int(r["rank"])

            result[key] = min(
                result[key] or rank,
                rank,
            )

    return result


def paired_results(old, new):

    a = hit_ranks(old)
    b = hit_ranks(new)

    require(
        set(a) == set(b),
        "Mismatched paired probes",
    )

    pairs = []

    for strategy, qid in sorted(a):

        x = a[strategy, qid]
        y = b[strategy, qid]

        diff = (x or 6) - (y or 6)

        pairs.append(
            dict(
                strategy=strategy,
                query_id=qid,

                minilm_rank_at_5=x,
                bge_rank_at_5=y,

                result=(
                    "BGE better"
                    if diff > 0
                    else "MiniLM better"
                    if diff < 0
                    else "Tie"
                ),
            )
        )

    return pairs


# ============================================================
# CONTROLLED TESTS
# ============================================================

def tests():

    old = [

        dict(
            strategy="fixed_words",
            query_id="Q1",
            rank=2,
            exact_source_span_hit=True,
        ),

        dict(
            strategy="fixed_words",
            query_id="Q2",
            rank=1,
            exact_source_span_hit=False,
        ),

        dict(
            strategy="fixed_words",
            query_id="Q3",
            rank=1,
            exact_source_span_hit=True,
        ),
    ]

    new = [

        dict(
            strategy="fixed_words",
            query_id="Q1",
            rank=1,
            exact_source_span_hit=True,
        ),

        dict(
            strategy="fixed_words",
            query_id="Q2",
            rank=1,
            exact_source_span_hit=False,
        ),

        dict(
            strategy="fixed_words",
            query_id="Q3",
            rank=2,
            exact_source_span_hit=True,
        ),
    ]

    p = paired_results(old, new)

    c = {
        "chunk_id": "x",
        "text": "one two",
    }

    m = dict(
        **c,
        embedding_row=0,
        text_sha256=s14.text_hash(c["text"]),
        embedding_piece_count=1,
        max_piece_tokens=4,
    )

    verify_metadata(
        [c],
        [m],
        256,
    )

    rejected = False

    try:

        verify_metadata(
            [c],
            [dict(m, embedding_row=1)],
            256,
        )

    except RuntimeError:

        rejected = True

    checks = {

        "paired_bge_improvement":
            p[0]["result"] == "BGE better",

        "paired_both_miss":
            p[1]["result"] == "Tie"
            and p[1]["bge_rank_at_5"] == 0,

        "paired_minilm_improvement":
            p[2]["result"] == "MiniLM better",

        "row_alignment_positive":
            True,

        "wrong_row_rejected":
            rejected,

        "unit_vector_validation":
            bool(
                np.allclose(
                    s14.unit_rows([[3, 4]])[0],
                    [0.6, 0.8],
                )
            ),

        "first_hit_rank":
            hit_ranks(old)["fixed_words", "Q1"] == 2,
    }

    print("\nCONTROLLED TESTS")

    for k, v in checks.items():

        print(
            ("PASS" if v else "FAIL")
            + " - "
            + k
        )

    require(
        all(checks.values()),
        "Controlled tests failed",
    )

    return checks


# ============================================================
# MODEL ENCODER CONFIGURATION
# ============================================================

def callbacks(model, expected_limit):

    require(
        model.get_sentence_embedding_dimension() == DIM
        and int(model.max_seq_length) == expected_limit,
        "Unexpected model configuration",
    )

    def length_fn(t):

        return len(
            model.tokenizer(
                t,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )["input_ids"]
        )

    def encode(texts):

        return model.encode(

            texts,

            device="cpu",

            batch_size=BATCH,

            prompt="",

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=False,
        )

    return encode, length_fn


# ============================================================
# MATCHED CPU SPEED BENCHMARK
# ============================================================

def benchmark(
    model_name,
    encoder,
    length_fn,
    limit,
    texts,
):

    # Warm-up is excluded from measured time.

    s14.embed_texts(
        texts[:8],
        encoder,
        length_fn,
        limit,
        DIM,
    )

    times = []

    for _ in range(2):

        start = time.perf_counter()

        v, counts, _ = s14.embed_texts(
            texts,
            encoder,
            length_fn,
            limit,
            DIM,
        )

        times.append(
            time.perf_counter() - start
        )

    sec = float(np.median(times))

    return dict(

        model=model_name,

        texts=len(texts),

        batch_size=BATCH,

        repeat_1_seconds=round(times[0], 4),

        repeat_2_seconds=round(times[1], 4),

        median_seconds=round(sec, 4),

        texts_per_second=round(
            len(texts) / sec,
            3,
        ),

        split_texts=sum(
            n > 1
            for n in counts
        ),

        token_limit=limit,
    )


# ============================================================
# MODEL COMPARISON METRICS
# ============================================================

def comparison_rows(name, smoke, artifacts, limit):

    m = {
        r["strategy"]: r
        for r in artifacts
    }

    return [

        dict(

            model=name,

            strategy=x["strategy"],

            queries=x["queries"],

            hits_at_1=x["source_hits_at_1"],

            hits_at_5=x["source_hits_at_5"],

            hit_at_5_pct=x["source_hit_at_5_pct"],

            mrr_at_5=x["mrr_at_5"],

            token_limit=limit,

            split_chunk_rows=
                m[x["strategy"]]["split_chunk_rows"],

            vector_rows=
                m[x["strategy"]]["vector_rows"],

            vector_mib=round(
                m[x["strategy"]]["vector_bytes"]
                / 1024**2,
                3,
            ),
        )

        for x in smoke
    ]


# ============================================================
# HTML COMPARISON DASHBOARD
# ============================================================

def dashboard(out, results, speeds, pairs):

    esc = lambda x: html.escape(
        str(x),
        quote=True,
    )

    def table(rows):

        keys = list(rows[0])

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

        for r in rows:

            result += "<tr>"

            result += "".join(
                "<td>"
                + esc(r[k])
                + "</td>"
                for k in keys
            )

            result += "</tr>"

        result += "</table></div>"

        return result

    bars = ""

    strategies = sorted({
        r["strategy"]
        for r in results
    })

    for strategy in strategies:

        bars += (
            "<h3>"
            + esc(strategy)
            + "</h3>"
        )

        for r in results:

            if r["strategy"] != strategy:
                continue

            v = r["hit_at_5_pct"]

            color = (
                "#53c8b4"
                if r["model"] == "MiniLM"
                else "#9a8af5"
            )

            bars += (

                f"<div class='barrow'>"

                f"<span>{esc(r['model'])}</span>"

                f"<div class='track'>"

                f"<div class='bar' "
                f"style='width:{v}%;"
                f"background:{color}'>"
                f"</div>"

                f"</div>"

                f"<b>{v:.2f}%</b>"

                f"</div>"
            )

    h = """
<!doctype html>

<html lang="en">

<meta charset="utf-8">

<title>
DocuMind AI | Model Comparison
</title>

<style>

body {
    background: #121824;
    color: #e5eef8;
    font: 15px system-ui;
    max-width: 1420px;
    margin: auto;
    padding: 28px;
}

h1, h2, h3, a {
    color: #62cfe9;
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

.scroll {
    overflow-x: auto;
}

.barrow {
    display: grid;
    grid-template-columns: 100px 1fr 80px;
    gap: 12px;
    margin: 9px 0;
    align-items: center;
}

.track {
    background: #202b3b;
    height: 21px;
    border-radius: 4px;
}

.bar {
    height: 100%;
    border-radius: 4px;
}

</style>

<h1>
DOCUMIND AI | Embedding Model Comparison
</h1>

<p>
Same chunk rows, same copied-source probes,
normalized cosine search. No query prefix.
Model-specific input limits.
Diagnostics only, not held-out retrieval accuracy.
</p>

<p>

<a href="model_comparison_metrics.csv">
Comparison metrics
</a> |

<a href="paired_probe_comparison.csv">
Paired probes
</a> |

<a href="speed_benchmark.csv">
Speed benchmark
</a> |

<a href="model_comparison_summary.json">
Summary
</a>

</p>

<h2>Top-5 exact source-span hits</h2>
"""

    h += (
        bars
        + "<h2>Model metrics</h2>"
        + table(results)
    )

    h += (
        "<h2>Matched 64-text CPU benchmark</h2>"
        + table(speeds)
    )

    h += (
        "<h2>Paired probe results "
        "(rank 0 = not found in top five)</h2>"
        + table(pairs)
        + "</html>"
    )

    (
        out / "model_comparison_dashboard.html"
    ).write_text(
        h,
        encoding="utf-8",
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    started = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 15 - EMBEDDING MODEL COMPARISON")
    print("=" * 60)

    checks = tests()

    print(
        "\nVerifying original chunks "
        "and saved MiniLM vectors..."
    )

    rows, upstream = s14.load_chunks()

    base = read_json(
        RUN14 / "embedding_summary.json"
    )

    require(
        base["total_vector_rows"]
        == sum(len(cs) for cs in rows.values()),
        "Total row mismatch",
    )

    probes, old_detail, old_sm = load_baseline(
        RUN14,
        rows,
        base,
    )

    texts = list(
        dict.fromkeys(
            c["text"]
            for cs in rows.values()
            for c in cs
        )
    )

    require(
        len(texts) == base["unique_encoded_texts"],
        "Unique text mismatch",
    )

    rng = np.random.default_rng(SEED)

    sample = [

        texts[i]

        for i in sorted(
            rng.choice(
                len(texts),
                min(64, len(texts)),
                replace=False,
            ).tolist()
        )
    ]

    import torch

    from huggingface_hub import snapshot_download

    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    torch.manual_seed(SEED)

    # --------------------------------------------------------
    # MINILM BASELINE SPEED BENCHMARK
    # --------------------------------------------------------

    path = Path(
        base["model_snapshot_path"]
    )

    require(
        s13.file_hash(
            path / "model.safetensors"
        ) == base["model_weights_sha256"],
        "MiniLM weights mismatch",
    )

    mini = SentenceTransformer(

        str(path),

        device="cpu",

        trust_remote_code=False,

        local_files_only=True,

        model_kwargs={
            "use_safetensors": True
        },
    )

    mini.eval()

    enc, length = callbacks(
        mini,
        256,
    )

    print(
        "\nBenchmarking MiniLM on identical sample..."
    )

    speeds = [

        benchmark(
            "MiniLM",
            enc,
            length,
            256,
            sample,
        )
    ]

    del enc, length, mini

    gc.collect()

    # --------------------------------------------------------
    # DOWNLOAD BGE MODEL
    # Regular local folder: avoids Windows symlink errors.
    # --------------------------------------------------------

    print(
        "\nDownloading pinned BGE model "
        "to regular local folder..."
    )

    snapshot = Path(

        snapshot_download(

            repo_id=MODEL_ID,

            revision=REVISION,

            local_dir=str(
                ROOT
                / "models"
                / "bge-small-en-v1.5"
                / REVISION
            ),

            allow_patterns=[

                "config.json",

                "config_sentence_transformers.json",

                "modules.json",

                "sentence_bert_config.json",

                "model.safetensors",

                "1_Pooling/config.json",

                "tokenizer.json",

                "tokenizer_config.json",

                "special_tokens_map.json",

                "vocab.txt",
            ],
        )
    )

    require(
        snapshot.name == REVISION,
        "Model location mismatch",
    )

    model = SentenceTransformer(

        str(snapshot),

        device="cpu",

        trust_remote_code=False,

        local_files_only=True,

        model_kwargs={
            "use_safetensors": True
        },
    )

    model.eval()

    enc, length = callbacks(
        model,
        LIMIT,
    )

    sanity = s14.unit_rows(
        enc([
            "AI risk management",
            "AI risk management",
        ])
    )

    require(
        float(sanity[0] @ sanity[1]) > 0.9999,
        "Identical text diagnostic failed",
    )

    speeds.append(

        benchmark(
            "BGE-small",
            enc,
            length,
            LIMIT,
            sample,
        )
    )

    # --------------------------------------------------------
    # FULL BGE EMBEDDING GENERATION
    # --------------------------------------------------------

    print(
        "\nEncoding all unique texts with BGE..."
    )

    start = time.perf_counter()

    gv, pieces, limits = s14.embed_texts(

        texts,

        enc,

        length,

        LIMIT,

        DIM,
    )

    encode_seconds = round(
        time.perf_counter() - start,
        3,
    )

    out = (

        ROOT
        / "outputs"
        / "embedding_model_comparison"
        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    out.mkdir(parents=True)

    index = {
        t: i
        for i, t in enumerate(texts)
    }

    vectors = {}
    metrics = []

    for strategy, cs in rows.items():

        print(
            "\nSaving and verifying BGE:",
            strategy,
        )

        a, m = s14.save_strategy(

            out,

            strategy,

            cs,

            index,

            gv,

            pieces,

            limits,

            LIMIT,

            DIM,
        )

        vectors[strategy] = a

        metrics.append(m)

    # --------------------------------------------------------
    # ENCODE IDENTICAL SOURCE QUERIES
    # --------------------------------------------------------

    qv, qcounts, qlimits = s14.embed_texts(

        [q["query"] for q in probes],

        enc,

        length,

        LIMIT,

        DIM,
    )

    qmeta = [

        dict(
            q,
            embedding_row=i,
            embedding_piece_count=qcounts[i],
            max_piece_tokens=qlimits[i],
        )

        for i, q in enumerate(probes)
    ]

    np.save(
        out / "query_embeddings.npy",
        qv,
        allow_pickle=False,
    )

    s14.save_jsonl(
        out / "query_metadata.jsonl",
        qmeta,
    )

    require(

        np.array_equal(

            np.load(
                out / "query_embeddings.npy",
                allow_pickle=False,
            ),

            qv,
        )

        and read_jsonl(
            out / "query_metadata.jsonl"
        ) == qmeta,

        "Query save mismatch",
    )

    # --------------------------------------------------------
    # RETRIEVAL COMPARISON
    # --------------------------------------------------------

    new_detail, new_sm = s14.smoke(
        rows,
        vectors,
        probes,
        qv,
    )

    combined = (

        comparison_rows(

            "MiniLM",

            old_sm,

            base["strategy_metrics"],

            256,
        )

        + comparison_rows(

            "BGE-small",

            new_sm,

            metrics,

            LIMIT,
        )
    )

    pairs = paired_results(
        old_detail,
        new_detail,
    )

    # --------------------------------------------------------
    # OUTPUT EXPORTS
    # --------------------------------------------------------

    s13.csv_out(
        out / "model_comparison_metrics.csv",
        combined,
    )

    s13.csv_out(
        out / "paired_probe_comparison.csv",
        pairs,
    )

    s13.csv_out(
        out / "speed_benchmark.csv",
        speeds,
    )

    details = (

        [
            dict(model="MiniLM", **r)
            for r in old_detail
        ]

        + [

            dict(model="BGE-small", **r)
            for r in new_detail
        ]
    )

    s13.csv_out(
        out / "retrieval_comparison_details.csv",
        details,
    )

    s14.save_jsonl(

        out / "benchmark_sample.jsonl",

        [

            dict(

                sample_id=i,

                text_sha256=s14.text_hash(t),
            )

            for i, t in enumerate(sample)
        ],
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = dict(

        project="DocuMind AI",

        step=15,

        documents=upstream["documents"],

        baseline_run=str(RUN14),

        baseline_model_id=base["model_id"],

        baseline_reverified=True,

        model_id=MODEL_ID,

        model_revision=REVISION,

        model_snapshot_path=str(snapshot),

        model_weights_sha256=s13.file_hash(
            snapshot / "model.safetensors"
        ),

        dimension=DIM,

        max_input_tokens=LIMIT,

        device="cpu",

        query_prefix="",

        split_policy=base["split_policy"],

        total_vector_rows=sum(
            len(cs)
            for cs in rows.values()
        ),

        unique_encoded_texts=len(texts),

        split_unique_texts=sum(
            n > 1
            for n in pieces
        ),

        maximum_encoded_piece_tokens=max(limits),

        bge_unique_encoding_seconds=encode_seconds,

        strategy_metrics=metrics,

        query_vectors=len(probes),

        smoke_metrics=new_sm,

        comparison_metrics=combined,

        speed_benchmark=speeds,

        paired_probe_rows=len(pairs),

        controlled_tests=checks,

        stage_passed=True,

        row_alignment_verified=True,

        no_silent_token_truncation=True,

        final_model_selected=False,

        final_strategy_selected=False,

        independent_retrieval_evaluated=False,

        ocr_retrieval_enabled=False,

        table_cell_retrieval_enabled=False,

        package_versions={

            k: md.version(k)

            for k in (

                "torch",

                "transformers",

                "sentence-transformers",

                "huggingface-hub",

                "numpy",
            )
        },

        scope=(

            "Paired copied-source diagnostics, "

            "not held-out accuracy. BGE uses no query "

            "prefix for matched passage probes. CPU "

            "sample benchmark excludes model loading."
        ),

        processing_seconds=round(

            time.perf_counter() - started,

            2,
        ),
    )

    dashboard(
        out,
        combined,
        speeds,
        pairs,
    )

    (
        out / "model_comparison_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("STEP 15 MODEL COMPARISON SUMMARY")
    print("=" * 60)

    print(
        json.dumps(summary, indent=2)
    )

    print("\nOutputs saved:", out)

    print("STEP 15 EXECUTION FINISHED")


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

            print(
                "\nALL CONTROLLED TESTS PASSED"
            )

        else:

            main()

    except Exception as exc:

        print(
            "STEP 15 STOPPED:",
            exc,
            file=sys.stderr,
        )

        sys.exit(1)