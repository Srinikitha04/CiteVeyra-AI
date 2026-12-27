
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time

from collections import Counter
from datetime import datetime
from pathlib import Path

from step37_intelligent_query_routing import (
    save_json,
    save_csv,
)

from step27_multi_document_qa import (
    load_documents,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = (
    ROOT / "outputs" / "multimodal_document_intelligence"
)

PROJECT = "CiteVeyra AI"

MAX_PAGES_PER_DOCUMENT = 3
MAX_IMAGES_PER_PAGE = 3
MAX_TABLES_PER_PAGE = 3
MAX_IMAGE_DIMENSION = 1400

FIGURE_PATTERN = re.compile(
    r"^\s*(?:figure|fig\.?)\s+[A-Za-z]?\d+",
    flags=re.I | re.M,
)

TABLE_PATTERN = re.compile(
    r"^\s*table\s+[A-Za-z]?\d+",
    flags=re.I | re.M,
)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def esc(value):

    return html.escape(
        str(value),
        quote=True,
    )


def caption_signals(text):

    figure_lines = []
    table_lines = []

    for line in text.splitlines():

        line = line.strip()

        # Exclude likely table-of-contents entries.
        if re.search(r"\.{4,}", line):

            continue

        if FIGURE_PATTERN.match(line):

            figure_lines.append(line[:250])

        if TABLE_PATTERN.match(line):

            table_lines.append(line[:250])

    return figure_lines, table_lines


def select_pages(pdf):

    candidates = []

    for index, page in enumerate(pdf):

        text = page.get_text("text")

        figures, tables = caption_signals(text)

        if figures or tables:

            candidates.append({
                "page_index": index,
                "figure_signals": figures,
                "table_signals": tables,
                "score": (
                    2 * len(figures)
                    + 2 * len(tables)
                ),
            })

    ranked = sorted(
        candidates,
        key=lambda item: (
            -item["score"],
            item["page_index"],
        ),
    )

    selected = []
    used = set()

    # Prefer a figure candidate.
    for item in ranked:

        if item["figure_signals"]:

            selected.append(item)

            used.add(item["page_index"])

            break

    # Prefer a different table candidate.
    for item in ranked:

        if (
            item["table_signals"]
            and item["page_index"] not in used
        ):

            selected.append(item)

            used.add(item["page_index"])

            break

    # Fill remaining slots with other caption candidates.
    for item in ranked:

        if len(selected) >= MAX_PAGES_PER_DOCUMENT:

            break

        if item["page_index"] in used:

            continue

        selected.append(item)

        used.add(item["page_index"])

    # A document without caption signals still gets
    # one page preview; this is not a detected figure.
    if not selected and len(pdf):

        selected.append({
            "page_index": 0,
            "figure_signals": [],
            "table_signals": [],
            "score": 0,
        })

    return selected, len(candidates)


def render_region(page, path, rectangle=None):

    import fitz

    region = (
        fitz.Rect(rectangle)
        if rectangle is not None
        else page.rect
    )

    region = region & page.rect

    if (
        region.is_empty
        or region.width <= 1
        or region.height <= 1
    ):

        raise ValueError(
            "Empty or invalid rendering region"
        )

    scale = min(
        2.0,
        MAX_IMAGE_DIMENSION / max(
            region.width,
            region.height,
        ),
    )

    pixmap = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        clip=region,
        alpha=False,
    )

    pixmap.save(str(path))

    if not path.is_file():

        raise RuntimeError("Rendered image missing")

    return {
        "width": pixmap.width,
        "height": pixmap.height,
        "bbox": [
            round(float(value), 3)
            for value in region
        ],
        "image_sha256": sha256_file(path),
    }


def controlled_tests():

    import fitz

    pdf = fitz.open()

    try:

        page = pdf.new_page()

        page.insert_text(
            (50, 50),
            "Figure 1 Example architecture",
        )

        page.insert_text(
            (50, 90),
            "Table 1 Example controls",
        )

        text = page.get_text("text")

        figures, tables = caption_signals(text)

        selected, count = select_pages(pdf)

        tests = {

            "figure_caption_detection": (
                len(figures) == 1
            ),

            "table_caption_detection": (
                len(tables) == 1
            ),

            "contents_entry_excluded": (
                caption_signals(
                    "Figure 1 Example ............ 5"
                ) == ([], [])
            ),

            "ordinary_text_not_figure": (
                caption_signals(
                    "This is ordinary text."
                ) == ([], [])
            ),

            "candidate_page_selected": (
                count == 1
                and selected[0]["page_index"] == 0
            ),

            "page_limit_enforced": (
                len(selected)
                <= MAX_PAGES_PER_DOCUMENT
            ),

            "valid_pdf_rendering": (
                page.get_pixmap().width > 0
            ),
        }

    finally:

        pdf.close()

    print("\nCONTROLLED TESTS")

    for name, passed in tests.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):

        raise RuntimeError(
            "Multimodal controlled tests failed"
        )

    return tests


def process_document(
    document_id,
    document,
    run,
):

    import fitz

    source_path = Path(document["path"])

    expected_hash = document["sha256"]

    before_hash = sha256_file(source_path)

    if before_hash != expected_hash:

        raise RuntimeError(
            f"Source PDF hash mismatch: {document_id}"
        )

    pdf = fitz.open(str(source_path))

    assets = []

    page_metrics = []

    table_records = []

    errors = []

    table_detection_available = False

    try:

        selected, candidate_count = select_pages(
            pdf
        )

        total_pages = len(pdf)

        for candidate in selected:

            page_index = candidate["page_index"]

            page_number = page_index + 1

            page = pdf[page_index]

            stem = (
                f"{document_id}_P{page_number:04d}"
            )

            source_link = (
                source_path.resolve().as_uri()
                + f"#page={page_number}"
            )

            common = {
                "document_id": document_id,
                "pdf_page": page_number,
                "source_sha256": expected_hash,
                "pdf_link": source_link,
            }

            preview = (
                run / "visual_assets"
                / f"{stem}_page.png"
            )

            preview_info = render_region(
                page,
                preview,
            )

            assets.append({
                **common,
                **preview_info,
                "asset_type": "page_preview",
                "asset_path": preview.relative_to(
                    run
                ).as_posix(),
                "figure_signals":
                    candidate["figure_signals"],
                "table_signals":
                    candidate["table_signals"],
            })

            image_count = 0
            table_count = 0
            drawing_count = 0

            try:

                drawing_count = len(
                    page.get_drawings()
                )

            except Exception as exc:

                errors.append({
                    "document_id": document_id,
                    "pdf_page": page_number,
                    "operation": "vector_inventory",
                    "error": str(exc),
                })

            # Extract visual regions occupied by
            # embedded raster images.
            try:

                image_info = page.get_image_info()

                image_boxes = set()

                for item in image_info:

                    if image_count >= MAX_IMAGES_PER_PAGE:

                        break

                    bbox = item.get("bbox")

                    if not bbox:

                        continue

                    rectangle = fitz.Rect(bbox)

                    if (
                        rectangle.width < 15
                        or rectangle.height < 15
                    ):

                        continue

                    box_key = tuple(
                        round(float(v), 2)
                        for v in rectangle
                    )

                    if box_key in image_boxes:

                        continue

                    image_boxes.add(box_key)

                    image_path = (
                        run / "visual_assets"
                        / (
                            f"{stem}_image_"
                            f"{image_count + 1:02d}.png"
                        )
                    )

                    info = render_region(
                        page,
                        image_path,
                        rectangle,
                    )

                    assets.append({
                        **common,
                        **info,
                        "asset_type":
                            "embedded_image_region",
                        "asset_path":
                            image_path.relative_to(
                                run
                            ).as_posix(),
                    })

                    image_count += 1

            except Exception as exc:

                errors.append({
                    "document_id": document_id,
                    "pdf_page": page_number,
                    "operation": "image_region",
                    "error": str(exc),
                })

            # Native table extraction on sampled pages.
            if hasattr(page, "find_tables"):

                table_detection_available = True

                try:

                    finder = page.find_tables()

                    for index, table in enumerate(
                        finder.tables[
                            :MAX_TABLES_PER_PAGE
                        ],
                        1,
                    ):

                        cells = table.extract()

                        if not cells:

                            continue

                        table_id = (
                            f"{stem}_T{index:02d}"
                        )

                        table_path = (
                            run / "tables"
                            / f"{table_id}.json"
                        )

                        table_data = {
                            **common,
                            "table_id": table_id,
                            "bbox": [
                                round(float(v), 3)
                                for v in table.bbox
                            ],
                            "rows": len(cells),
                            "columns": max(
                                len(row)
                                for row in cells
                            ),
                            "cells": cells,
                            "semantic_cell_accuracy_verified":
                                False,
                        }

                        save_json(
                            table_path,
                            table_data,
                        )

                        table_records.append(
                            table_data
                        )

                        table_image = (
                            run / "visual_assets"
                            / f"{table_id}.png"
                        )

                        info = render_region(
                            page,
                            table_image,
                            table.bbox,
                        )

                        assets.append({
                            **common,
                            **info,
                            "asset_type": "table_region",
                            "table_id": table_id,
                            "asset_path":
                                table_image.relative_to(
                                    run
                                ).as_posix(),
                            "table_data_path":
                                table_path.relative_to(
                                    run
                                ).as_posix(),
                        })

                        table_count += 1

                except Exception as exc:

                    errors.append({
                        "document_id": document_id,
                        "pdf_page": page_number,
                        "operation": "table_detection",
                        "error": str(exc),
                    })

            page_metrics.append({
                "document_id": document_id,
                "pdf_page": page_number,
                "figure_caption_signals": len(
                    candidate["figure_signals"]
                ),
                "table_caption_signals": len(
                    candidate["table_signals"]
                ),
                "vector_drawing_objects":
                    drawing_count,
                "embedded_image_regions":
                    image_count,
                "extracted_tables":
                    table_count,
            })

            print(
                f"  Page {page_number} | "
                f"Images: {image_count} | "
                f"Tables: {table_count} | "
                f"Vector objects: {drawing_count}"
            )

    finally:

        pdf.close()

    unchanged = (
        sha256_file(source_path)
        == before_hash
    )

    return {
        "document_id": document_id,
        "total_pages": total_pages,
        "candidate_pages": candidate_count,
        "selected_pages": len(selected),
        "source_pdf_unchanged": unchanged,
        "table_detection_available":
            table_detection_available,
        "assets": assets,
        "page_metrics": page_metrics,
        "table_records": table_records,
        "errors": errors,
    }


def build_dashboard(path, summary, assets):

    groups = {}

    for item in assets:

        groups.setdefault(
            item["document_id"], []
        ).append(item)

    sections = []

    for document_id, records in groups.items():

        cards = []

        for item in records:

            table_link = ""

            if item.get("table_data_path"):

                table_link = (
                    f"<p><a href="
                    f"'{esc(item['table_data_path'])}'>"
                    f"Extracted table data</a></p>"
                )

            captions = (
                item.get("figure_signals", [])
                + item.get("table_signals", [])
            )

            caption_text = " | ".join(captions)

            cards.append(f"""
            <div class="asset">
            <a href="{esc(item['asset_path'])}">
            <img src="{esc(item['asset_path'])}"
            loading="lazy" alt="PDF evidence">
            </a>
            <h3>{esc(item['asset_type'])}</h3>
            <p>PDF page {item['pdf_page']}</p>
            <p>{esc(caption_text)}</p>
            <a href="{esc(item['pdf_link'])}">
            Open source PDF</a>
            {table_link}
            </div>
            """)

        sections.append(f"""
        <section>
        <h2>{esc(document_id)}</h2>
        <div class="gallery">
        {''.join(cards)}
        </div>
        </section>
        """)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CiteVeyra AI | Multimodal Document Intelligence</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f6fa;color:#19283a;
font-family:Segoe UI,Arial,sans-serif}}
header{{background:#10283f;color:white;padding:35px 5%}}
main{{max-width:1250px;margin:auto;padding:24px}}
h1{{margin:0;font-size:36px}}
.metrics,.gallery{{display:grid;gap:16px;
grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}}
.metric,section{{background:white;
border:1px solid #dce5ee;border-radius:12px;
padding:22px;margin-bottom:16px}}
.number{{font-size:34px;font-weight:bold;color:#087e82}}
.asset{{border:1px solid #dce5ee;border-radius:8px;
padding:12px;background:#fafbfd}}
.asset img{{width:100%;height:250px;
object-fit:contain;background:white}}
.asset h3{{font-size:15px}}
a{{color:#087e82;overflow-wrap:anywhere}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;
background:#f0f4f8;padding:15px}}
</style>
</head>
<body>
<header>
<h1>CiteVeyra AI</h1>
<h2>Multimodal Document Intelligence</h2>
<p>Beyond documents. Grounded in evidence.</p>
</header>
<main>
<h3>{esc(summary['status'])}</h3>
<div class="metrics">
<div class="metric">Documents
<div class="number">{summary['documents_processed']}</div></div>
<div class="metric">Visual page previews
<div class="number">{summary['page_previews']}</div></div>
<div class="metric">Image regions
<div class="number">{summary['embedded_image_regions']}</div></div>
<div class="metric">Extracted tables
<div class="number">{summary['extracted_tables']}</div></div>
</div>
<p>Sampled visual evidence and native table detection.
Semantic interpretation and table-cell accuracy
have not been independently evaluated.</p>
<p>
<a href="visual_evidence_index.json">Visual evidence index</a> |
<a href="multimodal_page_metrics.csv">Page metrics</a> |
<a href="extracted_tables.json">Table data</a>
</p>
{''.join(sections)}
<h2>Execution Summary</h2>
<pre>{esc(json.dumps(summary,indent=2))}</pre>
</main>
</body>
</html>"""

    path.write_text(page, encoding="utf-8")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    args = parser.parse_args()

    started = time.perf_counter()

    print("=" * 60)
    print("CITEVEYRA AI")
    print("STEP 44 - MULTIMODAL DOCUMENT INTELLIGENCE")
    print("=" * 60)

    tests = controlled_tests()

    if args.self_test:

        print("\nALL CONTROLLED TESTS PASSED")
        return

    documents = load_documents()

    run = OUTPUT_ROOT / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    run.mkdir(parents=True, exist_ok=False)

    (run / "visual_assets").mkdir()

    (run / "tables").mkdir()

    results = []
    assets = []
    metrics = []
    tables = []
    errors = []

    for document_id, document in sorted(
        documents.items()
    ):

        print(f"\nProcessing {document_id}")

        try:

            result = process_document(
                document_id,
                document,
                run,
            )

            results.append(result)

            assets.extend(result["assets"])

            metrics.extend(result["page_metrics"])

            tables.extend(result["table_records"])

            errors.extend(result["errors"])

        except Exception as exc:

            errors.append({
                "document_id": document_id,
                "operation": "document_processing",
                "error": str(exc),
            })

            print(
                f"Processing error: {exc}"
            )

    counts = Counter(
        item["asset_type"]
        for item in assets
    )

    pdfs_unchanged = bool(
        len(results) == len(documents)
        and all(
            item["source_pdf_unchanged"]
            for item in results
        )
    )

    asset_integrity = bool(
        assets
        and all(
            (run / item["asset_path"]).is_file()
            and sha256_file(
                run / item["asset_path"]
            ) == item["image_sha256"]
            for item in assets
        )
    )

    table_available = any(
        item["table_detection_available"]
        for item in results
    )

    bounded = all(
        item["selected_pages"]
        <= MAX_PAGES_PER_DOCUMENT
        for item in results
    )

    passed = bool(
        all(tests.values())
        and len(results) == len(documents)
        and pdfs_unchanged
        and asset_integrity
        and bounded
        and counts["page_preview"] > 0
        and not errors
    )

    summary = {
        "project": PROJECT,
        "step": 44,
        "documents": len(documents),
        "documents_processed": len(results),
        "pdf_pages_scanned": sum(
            item["total_pages"]
            for item in results
        ),
        "candidate_visual_pages": sum(
            item["candidate_pages"]
            for item in results
        ),
        "selected_visual_pages": len(metrics),
        "page_previews": counts["page_preview"],
        "embedded_image_regions":
            counts["embedded_image_region"],
        "table_region_images":
            counts["table_region"],
        "extracted_tables": len(tables),
        "total_visual_assets": len(assets),
        "figure_caption_signals": sum(
            item["figure_caption_signals"]
            for item in metrics
        ),
        "table_caption_signals": sum(
            item["table_caption_signals"]
            for item in metrics
        ),
        "native_table_detection_available":
            table_available,
        "vector_drawing_objects": sum(
            item["vector_drawing_objects"]
            for item in metrics
        ),
        "max_pages_per_document":
            MAX_PAGES_PER_DOCUMENT,
        "bounded_sampling_verified": bounded,
        "asset_integrity_verified": asset_integrity,
        "original_pdfs_unchanged": pdfs_unchanged,
        "controlled_tests_passed": sum(tests.values()),
        "controlled_tests": tests,
        "execution_errors": len(errors),
        "new_model_download_requested": False,
        "vision_llm_used": False,
        "ocr_retrieval_enabled": False,
        "table_cell_retrieval_enabled": False,
        "semantic_visual_understanding_evaluated": False,
        "independent_table_cell_accuracy_evaluated": False,
        "existing_text_index_modified": False,
        "heldout_questions_used": 0,
        "multimodal_semantic_review_required": True,
        "stage_passed": passed,
        "status": (
            "MULTIMODAL_DOCUMENT_INTELLIGENCE_IMPLEMENTATION_PASSED"
            if passed
            else "REVIEW_REQUIRED"
        ),
        "scope": (
            "Sampled PDF visual evidence indexing, "
            "native table detection, embedded image "
            "region rendering and page provenance. "
            "Caption signals and vector objects are "
            "not independently verified figure boundaries."
        ),
        "processing_seconds": round(
            time.perf_counter() - started,
            2,
        ),
    }

    save_json(
        run / "visual_evidence_index.json",
        assets,
    )

    save_json(
        run / "extracted_tables.json",
        tables,
    )

    save_json(
        run / "multimodal_summary.json",
        summary,
    )

    save_json(
        run / "multimodal_execution_errors.json",
        errors,
    )

    save_csv(
        run / "multimodal_page_metrics.csv",
        metrics,
    )

    document_metrics = [
        {
            "document_id": item["document_id"],
            "total_pages": item["total_pages"],
            "candidate_pages": item["candidate_pages"],
            "selected_pages": item["selected_pages"],
            "visual_assets": len(item["assets"]),
            "extracted_tables":
                len(item["table_records"]),
            "source_pdf_unchanged":
                item["source_pdf_unchanged"],
        }
        for item in results
    ]

    save_csv(
        run / "multimodal_document_metrics.csv",
        document_metrics,
    )

    build_dashboard(
        run / "multimodal_dashboard.html",
        summary,
        assets,
    )

    print("\n" + "=" * 60)
    print("STEP 44 EXECUTION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2))
    print(f"\nOutputs saved: {run}")
    print(summary["status"])


if __name__ == "__main__":

    main()
