import argparse
import hashlib
import html
import importlib.metadata as md
import json
import os
import sys
import time

from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import step13_chunking_strategy_experiment as step13


ROOT = Path(__file__).resolve().parents[1]

RUN13 = (
    ROOT
    / "outputs"
    / "chunking_strategy_experiment"
    / "run_20261224_181835_613412"
)

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

REVISION = (
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)

DIM = 384

BATCH = 16

GROUP = 64

require = step13.require


# ============================================================
# VECTOR VALIDATION
# ============================================================

def text_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def unit_rows(x):

    x = np.asarray(
        x,
        dtype=np.float32,
    )

    require(
        x.ndim == 2
        and np.isfinite(x).all(),
        "Invalid vector array",
    )

    norms = np.linalg.norm(
        x,
        axis=1,
        keepdims=True,
    )

    require(
        np.all(norms > 1e-8),
        "Zero vector",
    )

    return (x / norms).astype(np.float32)


def check_vectors(a, n, dim):

    require(
        a.shape == (n, dim)
        and a.dtype == np.float32,

        "Vector shape/dtype mismatch",
    )

    require(
        np.isfinite(a).all(),
        "Nonfinite vector",
    )

    norms = np.linalg.norm(
        a,
        axis=1,
    )

    require(
        np.allclose(
            norms,
            1.0,
            atol=1e-5,
            rtol=0,
        ),
        "Vectors not unit normalized",
    )

    return norms


# ============================================================
# TOKEN-SAFE TEXT SPLITTING
# ============================================================

def split_text(text, length_fn, limit):

    words = text.split()

    require(
        bool(words)
        and " ".join(words) == text,

        "Unexpected whitespace or empty text",
    )

    def rec(ws):

        part = " ".join(ws)

        length = length_fn(part)

        if length <= limit:

            return [part]

        require(
            len(ws) > 1,
            "Single word exceeds tokenizer limit",
        )

        middle = len(ws) // 2

        return (
            rec(ws[:middle])
            + rec(ws[middle:])
        )

    parts = rec(words)

    require(
        " ".join(parts) == text,
        "Split text changed",
    )

    require(
        all(
            length_fn(p) <= limit
            for p in parts
        ),
        "Token limit exceeded",
    )

    return parts


# ============================================================
# BATCH EMBEDDING GENERATION
# ============================================================

def embed_texts(
    texts,
    encoder,
    length_fn,
    limit,
    dim,
):

    result = np.empty(
        (len(texts), dim),
        dtype=np.float32,
    )

    counts = []
    max_tokens = []

    for start in range(
        0,
        len(texts),
        GROUP,
    ):

        group = texts[start:start + GROUP]

        pieces = []
        owners = []

        for text in group:

            pp = split_text(
                text,
                length_fn,
                limit,
            )

            owners.append(len(pp))

            counts.append(len(pp))

            max_tokens.append(
                max(
                    length_fn(p)
                    for p in pp
                )
            )

            pieces.extend(pp)

        vectors = unit_rows(
            encoder(pieces)
        )

        check_vectors(
            vectors,
            len(pieces),
            dim,
        )

        offset = 0

        for i, n in enumerate(owners):

            weights = [
                len(p.split())

                for p in pieces[
                    offset:offset + n
                ]
            ]

            pooled = np.average(

                vectors[offset:offset + n],

                axis=0,

                weights=weights,

            )

            result[start + i] = unit_rows(
                pooled.reshape(1, -1)
            )[0]

            offset += n

        require(
            offset == len(pieces),
            "Piece accounting mismatch",
        )

        if (
            (start + GROUP) // GROUP % 10 == 0

            or start + len(group) == len(texts)
        ):

            print(
                f"Encoded "
                f"{start + len(group):,}/"
                f"{len(texts):,} unique texts",
                flush=True,
            )

    check_vectors(
        result,
        len(texts),
        dim,
    )

    return result, counts, max_tokens


# ============================================================
# SOURCE-SPAN RETRIEVAL CHECK
# ============================================================

def probe_hit(c, q):

    return (

        c["run_id"] == q["expected_run_id"]

        and c["run_word_start"]
        <= q["expected_start"]

        and c["run_word_end_exclusive"]
        >= q["expected_end"]

    )


# ============================================================
# CONTROLLED TESTS
# ============================================================

def tests():

    length = lambda x: len(x.split()) + 2

    long_text = (
        "one two three four five six seven eight"
    )

    parts = split_text(
        long_text,
        length,
        6,
    )

    def fake(items):

        return np.asarray(

            [
                [len(x), 2, 3]
                for x in items
            ],

            dtype=np.float32,
        )

    v, c, t = embed_texts(

        [
            "one two",
            long_text,
        ],

        fake,

        length,

        6,

        3,
    )

    q = {
        "expected_run_id": "A",
        "expected_start": 5,
        "expected_end": 8,
    }

    checks = {

        "short_text_no_split":
            split_text(
                "one two",
                length,
                6,
            ) == ["one two"],

        "long_text_split":
            len(parts) > 1,

        "all_words_preserved":
            " ".join(parts) == long_text,

        "all_pieces_token_safe":
            all(
                length(p) <= 6
                for p in parts
            ),

        "one_vector_per_chunk":
            v.shape == (2, 3),

        "split_counts":
            c == [1, 2],

        "unit_norm":
            np.allclose(
                np.linalg.norm(v, axis=1),
                1,
                atol=1e-5,
            ),

        "dedup_preserves_order":
            list(
                dict.fromkeys(["a", "b", "a"])
            ) == ["a", "b"],

        "full_span_hit":
            probe_hit(
                {
                    "run_id": "A",
                    "run_word_start": 3,
                    "run_word_end_exclusive": 9,
                },
                q,
            ),

        "partial_span_rejected":
            not probe_hit(
                {
                    "run_id": "A",
                    "run_word_start": 6,
                    "run_word_end_exclusive": 9,
                },
                q,
            ),

        "wrong_run_rejected":
            not probe_hit(
                {
                    "run_id": "B",
                    "run_word_start": 3,
                    "run_word_end_exclusive": 9,
                },
                q,
            ),

        "stable_ties":
            np.argsort(
                -np.asarray([0.5, 0.5, 0.2]),
                kind="stable",
            ).tolist() == [0, 1, 2],
    }

    checks = {

        k: bool(x)

        for k, x in checks.items()
    }

    print("\nCONTROLLED TESTS")

    for k, x in checks.items():

        print(
            ("PASS" if x else "FAIL")
            + " - "
            + k
        )

    require(
        all(checks.values()),
        "Controlled tests failed",
    )

    return checks


# ============================================================
# VERIFY STEP 13 ARTIFACTS
# ============================================================

def load_chunks():

    summary = step13.fixed.read_json(

        RUN13 / "experiment_summary.json"

    )

    require(

        summary["stage_passed"] is True

        and summary["chunk_artifacts_reverified"]
        is True,

        "Step 13 gate failed",
    )

    expected = {

        r["strategy"]: r

        for r in summary["strategy_metrics"]
    }

    require(
        set(expected) == set(step13.FILES),
        "Strategy mismatch",
    )

    rows = {}

    for strategy, path in step13.FILES.items():

        digest = step13.file_hash(path)

        require(
            digest == expected[strategy]["input_sha256"],

            "Input hash mismatch: " + strategy,
        )

        records = step13.fixed.read_jsonl(path)

        ids = set()

        for c in records:

            require(

                c["strategy"] == strategy

                and c["chunk_id"] not in ids,

                "Invalid chunk ID",
            )

            ids.add(c["chunk_id"])

            require(

                c["word_count"]
                == len(c["text"].split())

                and bool(c["source_spans"]),

                "Invalid text/source span",
            )

            require(

                c["evidence_type"]
                == "native_text_candidate"

                and c["ocr_evidence_enabled"]
                is False

                and c["table_cell_evidence_enabled"]
                is False,

                "Evidence policy mismatch",
            )

        require(

            len(records)
            == expected[strategy]["chunks"],

            "Chunk count mismatch",
        )

        require(
            step13.file_hash(path) == digest,
            "Input changed",
        )

        rows[strategy] = records

    return rows, summary


# ============================================================
# GENERATE KNOWN-SOURCE SMOKE QUERIES
# ============================================================

def make_probes(fixed_rows):

    docs = defaultdict(list)

    for c in fixed_rows:

        if c["word_count"] >= 100:

            docs[c["document_id"]].append(c)

    require(

        set(docs)
        == {
            c["document_id"]
            for c in fixed_rows
        },

        "Document lacks eligible probe",
    )

    probes = []

    for doc, cs in sorted(docs.items()):

        c = cs[len(cs) // 2]

        words = c["text"].split()

        offset = (len(words) - 25) // 2

        a = c["run_word_start"] + offset

        probes.append(

            dict(

                query_id=f"Q{len(probes) + 1:03}",

                query=" ".join(
                    words[offset:offset + 25]
                ),

                expected_document_id=doc,

                expected_run_id=c["run_id"],

                expected_page_id=c["page_id"],

                expected_start=a,

                expected_end=a + 25,

                query_type="copied_source_span_smoke",
            )
        )

    return probes


# ============================================================
# SAVE JSONL
# ============================================================

def save_jsonl(path, rows):

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for row in rows:

            f.write(

                json.dumps(
                    row,
                    ensure_ascii=True,
                    allow_nan=False,
                )

                + "\n"
            )


# ============================================================
# SAVE AND VERIFY VECTOR ARTIFACTS
# ============================================================

def save_strategy(
    out,
    strategy,
    rows,
    unique_index,
    all_vectors,
    pieces,
    limits,
    max_limit,
    dim,
):

    ids = np.asarray(

        [
            unique_index[c["text"]]
            for c in rows
        ],

        dtype=np.int64,
    )

    a = all_vectors[ids]

    norms = check_vectors(
        a,
        len(rows),
        dim,
    )

    vp = out / f"{strategy}_embeddings.npy"

    mp = out / f"{strategy}_metadata.jsonl"

    np.save(
        vp,
        a,
        allow_pickle=False,
    )

    metadata = []

    for i, c in enumerate(rows):

        j = int(ids[i])

        metadata.append(

            dict(

                **c,

                embedding_row=i,

                text_sha256=text_hash(c["text"]),

                embedding_piece_count=pieces[j],

                max_piece_tokens=limits[j],
            )
        )

    save_jsonl(
        mp,
        metadata,
    )

    reloaded = np.load(
        vp,
        allow_pickle=False,
    )

    check_vectors(
        reloaded,
        len(rows),
        dim,
    )

    require(

        np.array_equal(reloaded, a),

        "Saved vector mismatch",
    )

    readback = step13.fixed.read_jsonl(mp)

    require(
        readback == metadata,
        "Metadata readback mismatch",
    )

    require(

        all(

            r["embedding_row"] == i

            and r["text_sha256"]
            == text_hash(rows[i]["text"])

            and r["max_piece_tokens"]
            <= max_limit

            for i, r in enumerate(readback)
        ),

        "Row alignment or token limit failure",
    )

    metrics = dict(

        strategy=strategy,

        vector_rows=len(rows),

        dimension=dim,

        unique_texts=len(set(ids.tolist())),

        split_chunk_rows=sum(
            pieces[j] > 1
            for j in ids
        ),

        piece_occurrences=sum(
            pieces[j]
            for j in ids
        ),

        min_norm=float(norms.min()),

        max_norm=float(norms.max()),

        vector_bytes=vp.stat().st_size,

        vector_sha256=step13.file_hash(vp),

        metadata_sha256=step13.file_hash(mp),

        row_alignment_verified=True,
    )

    return reloaded, metrics


# ============================================================
# EXACT COSINE SEARCH SMOKE TEST
# ============================================================

def smoke(rows, vectors, probes, qv):

    detail = []
    metrics = []

    for strategy, cs in rows.items():

        a = vectors[strategy]

        hits1 = 0
        hits5 = 0

        rr = 0.0

        for i, q in enumerate(probes):

            require(

                any(
                    probe_hit(c, q)
                    for c in cs
                ),

                "Probe source not covered: "
                + q["query_id"],
            )

            scores = a @ qv[i]

            require(
                np.isfinite(scores).all(),
                "Invalid similarity",
            )

            top = np.argsort(

                -scores,

                kind="stable",

            )[:5]

            first = 0

            for rank, j in enumerate(top, 1):

                c = cs[int(j)]

                hit = probe_hit(c, q)

                if hit and not first:

                    first = rank

                detail.append(

                    dict(

                        strategy=strategy,

                        query_id=q["query_id"],

                        rank=rank,

                        chunk_id=c["chunk_id"],

                        document_id=c["document_id"],

                        page_id=c["page_id"],

                        cosine_score=round(
                            float(scores[j]),
                            6,
                        ),

                        exact_source_span_hit=hit,
                    )
                )

            hits1 += first == 1

            hits5 += first > 0

            rr += 1 / first if first else 0

        n = len(probes)

        metrics.append(

            dict(

                strategy=strategy,

                queries=n,

                source_hits_at_1=hits1,

                source_hits_at_5=hits5,

                source_hit_at_5_pct=round(
                    100 * hits5 / n,
                    2,
                ),

                mrr_at_5=round(
                    rr / n,
                    4,
                ),
            )
        )

    return detail, metrics


# ============================================================
# PCA VISUALIZATION
# ============================================================

def visualize(rows, a, out):

    rng = np.random.default_rng(42)

    doc_ids = sorted({

        c["document_id"]

        for c in rows
    })

    chosen = []

    for doc in doc_ids:

        ix = [

            i

            for i, c in enumerate(rows)

            if c["document_id"] == doc
        ]

        chosen.extend(

            sorted(

                rng.choice(

                    ix,

                    min(25, len(ix)),

                    replace=False,

                ).tolist()
            )
        )

    data = a[chosen].astype(np.float64)

    data -= data.mean(axis=0)

    _, s, vt = np.linalg.svd(
        data,
        full_matrices=False,
    )

    p = data @ vt[:2].T

    explained = (

        100 * sum(s[:2] ** 2) / sum(s ** 2)

        if sum(s ** 2) > 0

        else 0.0
    )

    points = [

        dict(

            chunk_id=rows[i]["chunk_id"],

            document_id=rows[i]["document_id"],

            pc1=float(p[j, 0]),

            pc2=float(p[j, 1]),
        )

        for j, i in enumerate(chosen)
    ]

    step13.csv_out(

        out / "embedding_pca_points.csv",

        points,
    )

    return points, float(explained)


# ============================================================
# EMBEDDING DASHBOARD
# ============================================================

def dashboard(out, summary, points):

    esc = lambda x: html.escape(
        str(x),
        quote=True,
    )

    def table(rows, keys):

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

    xs = [r["pc1"] for r in points]

    ys = [r["pc2"] for r in points]

    colors = [

        "#45c6e8",
        "#4cc9a7",
        "#f3b657",
        "#c28cef",
        "#ef7b91",
        "#94a8ff",
        "#d5d66a",
        "#70b6a7",
        "#f79660",
        "#b8b0e8",
        "#52a6ce",
        "#e1a5ca",
        "#83c66e",
        "#e8ca9b",
        "#adbad0",
    ]

    docs = sorted({

        p["document_id"]

        for p in points
    })

    palette = dict(zip(docs, colors))

    dots = ""

    for p in points:

        x = 4 + 92 * (
            p["pc1"] - min(xs)
        ) / (max(xs) - min(xs) or 1)

        y = 4 + 92 * (
            p["pc2"] - min(ys)
        ) / (max(ys) - min(ys) or 1)

        dots += (

            f"<span class='dot' "

            f"title='{esc(p['chunk_id'])}' "

            f"style='left:{x:.3f}%;"

            f"bottom:{y:.3f}%;"

            f"background:"
            f"{palette[p['document_id']]}'"

            f"></span>"
        )

    legend = " ".join(

        f"<span style='color:{palette[d]}'>"
        f"{esc(d)}</span>"

        for d in docs
    )

    h = """

<!doctype html>

<html lang="en">

<meta charset="utf-8">

<title>DocuMind AI | Embeddings</title>

<style>

body {
    background: #121824;
    color: #e5eef8;
    font: 15px system-ui;
    padding: 26px;
    max-width: 1400px;
    margin: auto;
}

h1, h2, a {
    color: #62cfe9;
}

table {
    border-collapse: collapse;
    width: 100%;
    background: #202b3b;
}

th, td {
    text-align: left;
    padding: 12px;
    border-bottom: 1px solid #425467;
}

.scroll {
    overflow-x: auto;
}

.plot {
    position: relative;
    height: 420px;
    background: #202b3b;
    border: 1px solid #526779;
    border-radius: 10px;
}

.dot {
    position: absolute;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    opacity: .8;
    transform: translate(-50%, 50%);
}

.legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin: 14px 0;
}

</style>

<h1>DOCUMIND AI | Text Embeddings</h1>

<p>
Local pretrained encoder;
all eligible chunk rows kept.
PCA visualization and copied-source passage
probes are diagnostics, not held-out retrieval accuracy.
</p>

"""

    h += (

        f"<p>{esc(summary['model_id'])} | "

        f"{summary['dimension']} dimensions | "

        f"{summary['total_vector_rows']:,} vectors | "

        f"{summary['unique_encoded_texts']:,} "
        f"unique texts encoded</p>"
    )

    h += """

<p>

<a href="embedding_summary.json">Summary</a>
|
<a href="embedding_metrics.csv">Embedding metrics</a>
|
<a href="retrieval_smoke_results.csv">Probe results</a>
|
<a href="embedding_pca_points.csv">PCA points</a>

</p>

<h2>Vector integrity</h2>

"""

    h += table(

        summary["strategy_metrics"],

        [

            "strategy",

            "vector_rows",

            "dimension",

            "unique_texts",

            "split_chunk_rows",

            "min_norm",

            "max_norm",
        ],
    )

    h += "<h2>Copied-source retrieval smoke test</h2>"

    h += table(

        summary["smoke_metrics"],

        list(summary["smoke_metrics"][0]),
    )

    h += (

        f"<h2>Fixed baseline | sampled PCA projection</h2>"

        f"<p>PC1 horizontal, PC2 vertical. "

        f"Variance represented: "

        f"{summary['pca_explained_variance_pct']:.2f}%.</p>"

        f"<div class='plot'>{dots}</div>"

        f"<div class='legend'>{legend}</div>"

        f"</html>"
    )

    (

        out / "embedding_dashboard.html"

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
    print("STEP 14 - TEXT EMBEDDING GENERATION")
    print("=" * 60)

    checks = tests()

    print("\nVerifying Step 13 chunk files...")

    rows, upstream = load_chunks()

    import torch

    from huggingface_hub import snapshot_download

    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(

        min(4, os.cpu_count() or 1)

    )

    torch.manual_seed(42)

    print("\nLoading pinned pretrained model...")

    snapshot = Path(

        snapshot_download(

            repo_id=MODEL_ID,

            revision=REVISION,

            local_dir=str(
                ROOT / "models" / "all-MiniLM-L6-v2" / REVISION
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

        "Unexpected model revision",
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

    dim = model.get_sentence_embedding_dimension()

    limit = int(model.max_seq_length)

    require(

        dim == DIM and limit == 256,

        "Unexpected model configuration",
    )

    def length_fn(text):

        return len(

            model.tokenizer(

                text,

                add_special_tokens=True,

                truncation=False,

                verbose=False,

            )["input_ids"]
        )

    def encoder(texts):

        return model.encode(

            texts,

            device="cpu",

            batch_size=BATCH,

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=False,
        )

    sanity = unit_rows(

        encoder([

            "AI risk management",

            "AI risk management",
        ])
    )

    check_vectors(sanity, 2, dim)

    require(

        float(sanity[0] @ sanity[1]) > 0.9999,

        "Identical-text vector diagnostic failed",
    )

    # Reuse vectors for exact duplicate text only.
    # All original chunk records remain separate.

    all_texts = list(

        dict.fromkeys(

            c["text"]

            for cs in rows.values()

            for c in cs
        )
    )

    index = {

        t: i

        for i, t in enumerate(all_texts)
    }

    print("\nUnique texts:", len(all_texts))

    print("Embedding all strategies locally on CPU...")

    g, pieces, limits = embed_texts(

        all_texts,

        encoder,

        length_fn,

        limit,

        dim,
    )

    out = (

        ROOT

        / "outputs"

        / "text_embeddings"

        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    out.mkdir(parents=True)

    vectors = {}
    metrics = []

    for strategy, cs in rows.items():

        print("\nSaving and checking:", strategy)

        a, m = save_strategy(

            out,

            strategy,

            cs,

            index,

            g,

            pieces,

            limits,

            limit,

            dim,
        )

        vectors[strategy] = a

        metrics.append(m)

    print("\nEncoding known-source query probes...")

    probes = make_probes(
        rows["fixed_words"]
    )

    qv, qpieces, qlimits = embed_texts(

        [q["query"] for q in probes],

        encoder,

        length_fn,

        limit,

        dim,
    )

    for i, q in enumerate(probes):

        q.update(

            embedding_row=i,

            embedding_piece_count=qpieces[i],

            max_piece_tokens=qlimits[i],
        )

    np.save(

        out / "query_embeddings.npy",

        qv,

        allow_pickle=False,
    )

    save_jsonl(

        out / "query_metadata.jsonl",

        probes,
    )

    require(

        np.array_equal(

            np.load(

                out / "query_embeddings.npy",

                allow_pickle=False,
            ),

            qv,
        )

        and step13.fixed.read_jsonl(
            out / "query_metadata.jsonl"
        ) == probes,

        "Query save mismatch",
    )

    print("\nRunning cosine search smoke test...")

    detail, sm = smoke(

        rows,

        vectors,

        probes,

        qv,
    )

    step13.csv_out(

        out / "embedding_metrics.csv",

        metrics,
    )

    step13.csv_out(

        out / "retrieval_smoke_results.csv",

        detail,
    )

    step13.csv_out(

        out / "retrieval_smoke_metrics.csv",

        sm,
    )

    print("\nGenerating PCA visualization...")

    points, explained = visualize(

        rows["fixed_words"],

        vectors["fixed_words"],

        out,
    )

    summary = dict(

        project="DocuMind AI",

        step=14,

        documents=upstream["documents"],

        eligible_words=upstream["eligible_words"],

        model_id=MODEL_ID,

        model_revision=REVISION,

        model_snapshot_path=str(snapshot),

        model_weights_sha256=step13.file_hash(

            snapshot / "model.safetensors"
        ),

        dimension=dim,

        max_input_tokens=limit,

        device="cpu",

        batch_size=BATCH,

        total_vector_rows=sum(

            len(cs)

            for cs in rows.values()
        ),

        unique_encoded_texts=len(all_texts),

        split_unique_texts=sum(

            n > 1

            for n in pieces
        ),

        maximum_encoded_piece_tokens=max(limits),

        split_policy=(

            "Recursive word-boundary split; "

            "word-count weighted normalized piece mean"
        ),

        strategy_metrics=metrics,

        query_vectors=len(probes),

        smoke_metrics=sm,

        query_type=(

            "Copied-source span diagnostic; "

            "not independent evaluation"
        ),

        pca_points=len(points),

        pca_explained_variance_pct=round(
            explained,
            4,
        ),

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

        controlled_tests=checks,

        stage_passed=True,

        row_alignment_verified=True,

        no_silent_token_truncation=True,

        independent_retrieval_evaluated=False,

        final_strategy_selected=False,

        ocr_retrieval_enabled=False,

        table_cell_retrieval_enabled=False,

        processing_seconds=round(

            time.perf_counter() - started,

            2,
        ),
    )

    dashboard(

        out,

        summary,

        points,
    )

    (

        out / "embedding_summary.json"

    ).write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8",
    )

    print("\n" + "=" * 60)

    print("STEP 14 EMBEDDING SUMMARY")

    print("=" * 60)

    print(
        json.dumps(summary, indent=2)
    )

    print("\nOutputs saved:", out)

    print("STEP 14 EXECUTION FINISHED")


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

    except Exception as e:

        print(

            "STEP 14 STOPPED:",

            e,

            file=sys.stderr,
        )

        sys.exit(1)