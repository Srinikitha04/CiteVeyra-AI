import csv
import json
import sys
import time
import html
import re
import shutil
from pathlib import Path
from collections import defaultdict

import pymupdf
import pytesseract

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from documind.ocr_tables import configure_tesseract


DATA = ROOT / "data" / "processed"

QA = ROOT / "outputs" / "document_processing_qa"

OUTPUT = ROOT / "outputs" / "extraction_improvement"

OUTPUT.mkdir(parents=True, exist_ok=True)

PREVIEWS = OUTPUT / "previews"

PREVIEWS.mkdir(exist_ok=True)


# Logical columns reviewed from original page images.
# None represents a page without a real table.

EXPECTED_COLUMNS = {
    "S005": 3,
    "S006": 4,
    "S007": 3,
    "S008": 2,
    "S009": 3,
    "S010": 2,
    "S011": 4,
    "S012": 3,
    "S013": 4,
    "S014": 3,
    "S015": 4,
    "S016": 2,
    "S017": None,
    "S018": 2,
    "S019": 3,
    "S020": 4
}


# Selected source-text anchors.
# Anchor matching is not full-text OCR accuracy.

OCR_ANCHORS = {
    "S001": [
        "NIST AI 100-1",
        "Artificial Intelligence Risk Management",
        "Framework (AI RMF 1.0)"
    ],
    "S002": [
        "10.6028/NIST.AI.100-1",
        "This publication is available free of charge"
    ],
    "S003": [
        "Critical Infrastructure Cybersecurity",
        "Version 1.1",
        "April 16, 2018"
    ],
    "S004": [
        "NIST SP 800-63-4",
        "VOIP",
        "Voice-Over-IP",
        "XSS",
        "Cross-Site Scripting"
    ]
}


def load_jsonl(path):

    with path.open("r", encoding="utf-8-sig") as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def load_csv(path):

    with path.open(
        "r", encoding="utf-8-sig"
    ) as f:

        return list(csv.DictReader(f))


def normalize_spaces(text):

    return re.sub(
        r"\s+", " ", text or ""
    ).strip()


def anchor_results(text, anchors):

    normalized = normalize_spaces(text)

    return {
        anchor: anchor in normalized
        for anchor in anchors
    }


def bbox_iou(first, second):

    a = pymupdf.Rect(first)
    b = pymupdf.Rect(second)

    intersection = (a & b).get_area()

    union = (
        a.get_area()
        + b.get_area()
        - intersection
    )

    return intersection / union if union else 0.0


def improved_ocr(page):

    pixmap = page.get_pixmap(
        dpi=300,
        colorspace=pymupdf.csGRAY,
        alpha=False
    )

    image = Image.frombytes(
        "L",
        (pixmap.width, pixmap.height),
        pixmap.samples
    )

    enhanced = ImageOps.autocontrast(image)

    return pytesseract.image_to_string(
        enhanced,
        lang="eng",
        config="--psm 3"
    ).strip()


def extract_candidates(page, minimum_edge):

    finder = page.find_tables(
        strategy="lines_strict",
        use_layout=False,
        edge_min_length=minimum_edge
    )

    candidates = []

    for table in finder.tables:

        candidates.append({
            "bbox": list(table.bbox),
            "row_count": table.row_count,
            "column_count": table.col_count,
            "cells": table.extract()
        })

    return candidates


def match_candidate(candidates, old_bbox):

    if not candidates:
        return None, 0.0

    best = max(
        candidates,
        key=lambda t: bbox_iou(
            t["bbox"], old_bbox
        )
    )

    score = bbox_iou(
        best["bbox"], old_bbox
    )

    if score < 0.25:
        return None, score

    return best, score


def table_html(record):

    if record is None:
        return "<p>No matching table detected.</p>"

    output = "<table>"

    for row in record["cells"]:

        output += "<tr>"

        for cell in row:

            value = (
                "" if cell is None
                else str(cell)
            )

            output += (
                "<td>"
                + html.escape(value)
                + "</td>"
            )

        output += "</tr>"

    return output + "</table>"


def write_csv(path, rows):

    fields = [
        "sample_id",
        "review_type",
        "method",
        "expected_columns",
        "detected_columns",
        "detected_rows",
        "page_candidates",
        "matched_iou",
        "anchor_hits",
        "anchor_total",
        "diagnostic_pass"
    ]

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    started = time.perf_counter()

    configure_tesseract()

    documents = {
        row["document_id"]: row
        for row in load_csv(
            ROOT / "outputs"
            / "document_validation"
            / "validated_documents.csv"
        )
    }

    pages = {
        row["page_id"]: row
        for row in load_jsonl(
            DATA / "pages_enriched.jsonl"
        )
    }

    old_tables = {
        row["table_id"]: row
        for row in load_jsonl(
            DATA / "tables.jsonl"
        )
    }

    samples = load_csv(
        QA / "manual_review_results.csv"
    )

    expected_ids = (
        set(OCR_ANCHORS)
        | set(EXPECTED_COLUMNS)
    )

    actual_ids = {
        row["sample_id"]
        for row in samples
    }

    if len(samples) != 20 or actual_ids != expected_ids:

        raise ValueError(
            "Reviewed sample alignment failed."
        )

    metrics = []
    extracted_results = []
    sections = []

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 08A - EXTRACTION IMPROVEMENT")
    print("=" * 60)

    for sample in samples:

        sid = sample["sample_id"]
        doc_id = sample["document_id"]

        page_number = int(
            sample["page_number"]
        )

        source = (
            ROOT
            / documents[doc_id]["validated_path"]
        )

        print(
            f"\n{sid} | {doc_id} | "
            f"Page {page_number} | "
            f"{sample['review_type']}"
        )

        shutil.copy2(
            QA / "review_previews" / f"{sid}.png",
            PREVIEWS / f"{sid}.png"
        )

        cards = []

        with pymupdf.open(source) as pdf:

            page = pdf[page_number - 1]

            if sample["review_type"] == "OCR":

                original_page = next(
                    row for row in pages.values()
                    if row["document_id"] == doc_id
                    and int(row["page_number"])
                    == page_number
                )

                baseline = (
                    original_page.get("ocr_text")
                    or ""
                )

                improved = improved_ocr(page)

                methods = {
                    "baseline_200dpi": baseline,
                    "enhanced_300dpi": improved
                }

                for method, text in methods.items():

                    checks = anchor_results(
                        text, OCR_ANCHORS[sid]
                    )

                    hits = sum(checks.values())

                    passed = all(checks.values())

                    metrics.append({
                        "sample_id": sid,
                        "review_type": "OCR",
                        "method": method,
                        "anchor_hits": hits,
                        "anchor_total": len(checks),
                        "diagnostic_pass": passed
                    })

                    extracted_results.append({
                        "sample_id": sid,
                        "method": method,
                        "text": text,
                        "anchor_checks": checks
                    })

                    print(
                        method,
                        f"anchors: {hits}/{len(checks)}"
                    )

                    cards.append(
                        "<article>"
                        f"<h3>{method}</h3>"
                        f"<p>Anchors: {hits}/{len(checks)}</p>"
                        f"<pre>{html.escape(text)}</pre>"
                        "</article>"
                    )

            else:

                old = old_tables[
                    sample["table_id"]
                ]

                expected = EXPECTED_COLUMNS[sid]

                variants = [
                    (
                        "baseline_lines",
                        old,
                        None,
                        1.0
                    )
                ]

                for name, edge_length in [
                    ("strict_lines", 3),
                    ("strict_long_edges", 12)
                ]:

                    candidates = extract_candidates(
                        page, edge_length
                    )

                    if expected is None:

                        selected = (
                            candidates[0]
                            if candidates else None
                        )

                        score = 0.0

                    else:

                        selected, score = match_candidate(
                            candidates, old["bbox"]
                        )

                    variants.append((
                        name,
                        selected,
                        len(candidates),
                        score
                    ))

                for method, record, count, score in variants:

                    columns = (
                        record["column_count"]
                        if record else 0
                    )

                    rows = (
                        record["row_count"]
                        if record else 0
                    )

                    passed = (
                        record is None and count == 0
                        if expected is None
                        else record is not None
                        and columns == expected
                    )

                    metrics.append({
                        "sample_id": sid,
                        "review_type": "TABLE",
                        "method": method,
                        "expected_columns": (
                            expected
                            if expected is not None
                            else "NO_TABLE"
                        ),
                        "detected_columns": columns,
                        "detected_rows": rows,
                        "page_candidates": count,
                        "matched_iou": round(score, 4),
                        "diagnostic_pass": passed
                    })

                    extracted_results.append({
                        "sample_id": sid,
                        "method": method,
                        "record": record,
                        "page_candidates": count
                    })

                    print(
                        method,
                        f"rows={rows}",
                        f"columns={columns}",
                        f"diagnostic_pass={passed}"
                    )

                    color = (
                        "#4ade80"
                        if passed
                        else "#f87171"
                    )

                    cards.append(
                        "<article>"
                        f"<h3>{method}</h3>"
                        f"<p style='color:{color}'>"
                        f"Rows: {rows} | Columns: {columns}"
                        "</p>"
                        + table_html(record)
                        + "</article>"
                    )

        sections.append(
            "<section>"
            f"<h2>{sid} | {doc_id} | Page {page_number}</h2>"
            f"<img src='previews/{sid}.png'>"
            "<div class='comparison'>"
            + "".join(cards)
            + "</div></section>"
        )

    write_csv(
        OUTPUT / "improvement_metrics.csv",
        metrics
    )

    with (
        OUTPUT / "comparison_records.jsonl"
    ).open("w", encoding="utf-8") as f:

        for record in extracted_results:

            f.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

    grouped = defaultdict(list)

    for row in metrics:

        grouped[row["method"]].append(row)

    method_results = []

    for method, rows in grouped.items():

        passed = sum(
            row["diagnostic_pass"]
            for row in rows
        )

        method_results.append({
            "method": method,
            "samples": len(rows),
            "diagnostic_passes": passed,
            "diagnostic_failures": len(rows) - passed
        })

    summary = {
        "project": "DocuMind AI",
        "step": "08A",
        "experiment": "Extraction quality improvement",
        "reviewed_samples": len(samples),
        "ocr_samples": len(OCR_ANCHORS),
        "table_samples": len(EXPECTED_COLUMNS),
        "method_results": method_results,
        "original_data_preserved": True,
        "full_dataset_reprocessed": False,
        "semantic_review_completed": False,
        "independent_holdout_evaluated": False,
        "experiment_completed": True,
        "status": "COMPARISON REVIEW REQUIRED",
        "scope": (
            "OCR anchor checks and logical column diagnostics "
            "on previously reviewed samples. "
            "Not full semantic accuracy or unbiased evaluation."
        ),
        "processing_seconds": round(
            time.perf_counter() - started, 2
        )
    }

    (
        OUTPUT / "improvement_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    dashboard = """
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <title>DocuMind AI - Quality Improvement</title>
    <style>
      body {
        background: #10151e;
        color: #e2e8f0;
        font-family: Arial, sans-serif;
        margin: 30px;
      }

      h1, h2, h3 {
        color: #38bdf8;
      }

      section {
        background: #1e293b;
        padding: 20px;
        margin-bottom: 30px;
        border-radius: 12px;
      }

      img {
        display: block;
        max-width: 700px;
        width: 100%;
        margin: 20px auto;
      }

      .comparison {
        display: grid;
        grid-template-columns:
          repeat(auto-fit, minmax(280px, 1fr));
        gap: 15px;
      }

      article {
        overflow: auto;
        padding: 12px;
        background: #111827;
        border-radius: 8px;
      }

      table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12px;
      }

      td {
        border: 1px solid #64748b;
        padding: 6px;
        overflow-wrap: anywhere;
      }

      pre {
        white-space: pre-wrap;
        overflow-wrap: anywhere;
      }
    </style>
    </head>

    <body>
    <h1>DOCUMIND AI | Extraction Quality Improvement</h1>
    <p>Original PDF pages and alternative extraction results.
    Diagnostic checks are not proof of semantic accuracy.</p>
    """

    dashboard += "".join(sections)

    dashboard += "</body></html>"

    (
        OUTPUT / "improvement_dashboard.html"
    ).write_text(
        dashboard, encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("STEP 08A IMPROVEMENT SUMMARY")
    print("=" * 60)

    print(
        json.dumps(summary, indent=2)
    )

    print("\nOutputs saved:", OUTPUT)

    print("STEP 08A EXPERIMENT FINISHED")


if __name__ == "__main__":
    main()