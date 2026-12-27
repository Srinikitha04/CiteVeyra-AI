
import csv
import hashlib
import html
import json
import random
import time
from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "unseen_page_testing"
PREVIEWS = OUTPUT / "previews"

SEED = 42
SAMPLES_PER_GROUP = 10


def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def select_diverse_pages(pages, count, rng):
    groups = {}

    for page in pages:
        groups.setdefault(
            page["document_id"], []
        ).append(page)

    document_ids = sorted(groups)
    rng.shuffle(document_ids)

    for group in groups.values():
        rng.shuffle(group)

    selected = []

    while len(selected) < count:
        added = False

        for doc_id in document_ids:
            if groups[doc_id]:
                selected.append(groups[doc_id].pop())
                added = True

            if len(selected) == count:
                break

        if not added:
            break

    if len(selected) != count:
        raise RuntimeError("Insufficient eligible unseen pages.")

    return selected


def extract_tables(page, strategy):
    finder = page.find_tables(
        strategy=strategy,
        use_layout=False,
        edge_min_length=3
    )

    records = []

    for index, table in enumerate(finder.tables, 1):
        cells = table.extract()

        records.append({
            "table_number": index,
            "bbox": list(table.bbox),
            "row_count": table.row_count,
            "column_count": table.col_count,
            "cells": cells
        })

    return records


def render_tables(records):
    if not records:
        return "<p>No table candidates detected.</p>"

    result = ""

    for record in records:
        result += (
            f"<h4>Table {record['table_number']} | "
            f"{record['row_count']} rows | "
            f"{record['column_count']} columns</h4>"
        )

        result += '<div class="table-wrap"><table>'

        for row in record["cells"]:
            result += "<tr>"

            for cell in row:
                value = (
                    "[Merged / absent cell]"
                    if cell is None else str(cell)
                )

                result += (
                    "<td>"
                    + html.escape(value).replace("\n", "<br>")
                    + "</td>"
                )

            result += "</tr>"

        result += "</table></div>"

    return result


def main():
    started = time.perf_counter()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 08C - UNSEEN PAGE TESTING")
    print("=" * 60)

    pages = read_jsonl(
        ROOT / "data" / "processed" / "pages_enriched.jsonl"
    )

    validated = read_csv(
        ROOT / "outputs" / "document_validation"
        / "validated_documents.csv"
    )

    previous_review = read_csv(
        ROOT / "outputs" / "document_processing_qa"
        / "manual_review_queue.csv"
    )

    excluded = {
        (
            row["document_id"],
            int(row["page_number"])
        )
        for row in previous_review
    }

    documents = {
        row["document_id"]: row
        for row in validated
    }

    if len(pages) != 2302:
        raise RuntimeError("Unexpected page count.")

    page_keys = {
        (page["document_id"], int(page["page_number"]))
        for page in pages
    }

    if len(page_keys) != len(pages):
        raise RuntimeError("Duplicate page records found.")

    print("\nVerifying source document hashes...")

    for doc_id, record in documents.items():
        path = ROOT / record["validated_path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        if file_hash(path).lower() != record["sha256"].lower():
            raise RuntimeError(
                f"Source hash mismatch: {doc_id}"
            )

    print("Source document hashes verified.")

    eligible = [
        page for page in pages
        if (
            page["document_id"],
            int(page["page_number"])
        ) not in excluded
    ]

    candidate_pages = [
        page for page in eligible
        if int(page["table_count"]) > 0
    ]

    non_candidate_pages = [
        page for page in eligible
        if int(page["table_count"]) == 0
    ]

    rng = random.Random(SEED)

    selected = [
        ("previous_candidate", page)
        for page in select_diverse_pages(
            candidate_pages, SAMPLES_PER_GROUP, rng
        )
    ] + [
        ("previous_no_candidate", page)
        for page in select_diverse_pages(
            non_candidate_pages, SAMPLES_PER_GROUP, rng
        )
    ]

    rng.shuffle(selected)

    manifest = []

    for index, (group, page) in enumerate(selected, 1):
        manifest.append({
            "sample_id": f"H{index:03d}",
            "document_id": page["document_id"],
            "page_number": int(page["page_number"]),
            "page_id": page["page_id"],
            "selection_group": group
        })

    # Freeze the sample before running extraction.

    (OUTPUT / "sample_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    records = []
    metrics = []
    failures = []

    for sample in manifest:
        sample_id = sample["sample_id"]
        doc_id = sample["document_id"]
        page_number = sample["page_number"]

        try:
            source = ROOT / documents[doc_id]["validated_path"]

            with pymupdf.open(source) as pdf:
                page = pdf[page_number - 1]

                preview_path = PREVIEWS / f"{sample_id}.png"

                page.get_pixmap(
                    matrix=pymupdf.Matrix(1.7, 1.7),
                    alpha=False
                ).save(str(preview_path))

                baseline = extract_tables(page, "lines")
                improved = extract_tables(page, "lines_strict")

            record = {
                **sample,
                "baseline_tables": baseline,
                "strict_tables": improved,
                "semantic_review_status": "PENDING"
            }

            records.append(record)

            metrics.append({
                **sample,
                "baseline_candidates": len(baseline),
                "strict_candidates": len(improved),
                "review_status": "PENDING"
            })

            print(
                f"{sample_id} | {doc_id} | "
                f"Page {page_number} | "
                f"Baseline={len(baseline)} | "
                f"Strict={len(improved)}"
            )

        except Exception as error:
            failures.append({
                **sample,
                "error": str(error)
            })

            print(
                f"FAILED: {sample_id} | {error}"
            )

    with (
        OUTPUT / "unseen_comparison_records.jsonl"
    ).open("w", encoding="utf-8") as file:

        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    if metrics:
        with (
            OUTPUT / "unseen_page_metrics.csv"
        ).open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=list(metrics[0])
            )

            writer.writeheader()
            writer.writerows(metrics)

    dashboard = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>DocuMind AI - Unseen Page Testing</title>
<style>
body {
    margin: 25px;
    background: #10151d;
    color: #e8edf5;
    font-family: Arial, sans-serif;
}
h1, h2, h3 { color: #38bdf8; }
.card {
    background: #1c2737;
    padding: 20px;
    margin-bottom: 25px;
    border-radius: 12px;
}
img {
    max-width: 100%;
    background: white;
}
.comparison {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
}
.comparison > div { min-width: 0; }
.table-wrap { overflow-x: auto; }
table {
    border-collapse: collapse;
    font-size: 12px;
    margin-bottom: 15px;
}
td {
    padding: 8px;
    border: 1px solid #607080;
    vertical-align: top;
    min-width: 75px;
}
summary { cursor: pointer; padding: 10px; }
@media(max-width: 900px) {
    .comparison { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<h1>DOCUMIND AI | Unseen Page Testing</h1>
<p>Previously unreviewed pages.
Candidate counts are not accuracy measurements.
Semantic verification is pending.</p>
"""

    for record in records:
        sample_id = record["sample_id"]

        dashboard += f"""
<section class="card">
<h2>{sample_id} | {record['document_id']}
| PDF page {record['page_number']}</h2>
<p>Selection group: {record['selection_group']}</p>

<details open>
<summary>Original PDF page</summary>

<img loading="lazy"
src="previews/{sample_id}.png"
alt="Original PDF page">
</details>

<div class="comparison">

<div>
<h3>Baseline line detection</h3>
<p>Candidates: {len(record['baseline_tables'])}</p>
{render_tables(record['baseline_tables'])}
</div>

<div>
<h3>Strict line detection</h3>
<p>Candidates: {len(record['strict_tables'])}</p>
{render_tables(record['strict_tables'])}
</div>

</div>
</section>
"""

    dashboard += "</body></html>"

    (OUTPUT / "unseen_page_dashboard.html").write_text(
        dashboard,
        encoding="utf-8"
    )

    (OUTPUT / "failures.json").write_text(
        json.dumps(failures, indent=2),
        encoding="utf-8"
    )

    summary = {
        "project": "DocuMind AI",
        "step": "08C",
        "dataset_pages": len(pages),
        "verified_source_hashes": len(documents),
        "previous_review_pages_excluded": len(excluded),
        "random_seed": SEED,
        "selected_pages": len(manifest),
        "processed_pages": len(records),
        "distinct_sample_documents": len({
            item["document_id"] for item in manifest
        }),
        "previous_candidate_samples": SAMPLES_PER_GROUP,
        "previous_no_candidate_samples": SAMPLES_PER_GROUP,
        "baseline_table_candidates": sum(
            len(record["baseline_tables"])
            for record in records
        ),
        "strict_table_candidates": sum(
            len(record["strict_tables"])
            for record in records
        ),
        "failed_pages": len(failures),
        "semantic_review_completed": False,
        "original_data_preserved": True,
        "experiment_completed": (
            len(records) == len(manifest)
            and not failures
        ),
        "status": (
            "VISUAL REVIEW REQUIRED"
            if not failures
            else "PROCESSING ERRORS"
        ),
        "scope": (
            "Unseen-page comparison. Previous candidate "
            "groups are sampling labels, not ground truth."
        ),
        "processing_seconds": round(
            time.perf_counter() - started, 2
        )
    }

    (OUTPUT / "unseen_page_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("STEP 08C UNSEEN PAGE SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nOutputs saved:", OUTPUT)

    if not summary["experiment_completed"]:
        raise SystemExit(1)

    print("STEP 08C EXECUTION FINISHED")
    print("VISUAL REVIEW PENDING")


if __name__ == "__main__":
    main()
