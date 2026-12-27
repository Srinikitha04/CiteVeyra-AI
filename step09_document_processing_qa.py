import csv
import json
import hashlib
import time
import math
import html
from pathlib import Path
from collections import Counter, defaultdict

import pymupdf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

OUTPUT = ROOT / "outputs" / "document_processing_qa"

STEP08 = (
    ROOT / "outputs" / "ocr_table_extraction_v2"
    / "ocr_table_summary.json"
)

VALIDATED = (
    ROOT / "outputs" / "document_validation"
    / "validated_documents.csv"
)

issues = []


def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def write_csv(path, rows, fields):
    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def check(condition, check_name, reference=""):
    if not condition:
        issues.append({
            "check": check_name,
            "reference": reference
        })


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def valid_bbox(bbox):
    return (
        isinstance(bbox, (list, tuple))
        and len(bbox) == 4
        and all(
            isinstance(v, (int, float))
            and math.isfinite(v)
            for v in bbox
        )
        and bbox[2] > bbox[0]
        and bbox[3] > bbox[1]
    )


def create_review(samples, documents, pages):

    previews = OUTPUT / "review_previews"
    previews.mkdir(exist_ok=True)

    review_rows = []
    sections = []

    for index, (kind, record) in enumerate(
        samples, start=1
    ):
        sample_id = f"S{index:03d}"
        page = pages[record["page_id"]]

        doc_id = page["document_id"]
        page_number = int(page["page_number"])

        source = ROOT / documents[doc_id]["validated_path"]

        image_name = f"{sample_id}.png"

        with pymupdf.open(source) as pdf:
            pdf_page = pdf[page_number - 1]

            pixmap = pdf_page.get_pixmap(
                dpi=120, alpha=False
            )

            pixmap.save(
                str(previews / image_name)
            )

        if kind == "OCR":
            extracted = (
                "<pre>"
                + html.escape(
                    page.get("ocr_text") or ""
                )
                + "</pre>"
            )
        else:
            extracted = '<table>'

            for row in record["cells"]:
                extracted += "<tr>"

                for cell in row:
                    value = (
                        "" if cell is None
                        else str(cell)
                    )
                    extracted += (
                        "<td>"
                        + html.escape(value)
                        + "</td>"
                    )

                extracted += "</tr>"

            extracted += "</table>"

        review_rows.append({
            "sample_id": sample_id,
            "review_type": kind,
            "document_id": doc_id,
            "page_number": page_number,
            "table_id": record.get("table_id", ""),
            "status": "PENDING",
            "notes": ""
        })

        sections.append(f"""
        <section>
          <h2>{sample_id} | {kind} |
          {doc_id} | PDF page {page_number}</h2>

          <p>{html.escape(str(page.get("title", "")))}</p>

          <div class="comparison">
            <div>
              <h3>Original PDF page</h3>
              <img src="review_previews/{image_name}">
            </div>

            <div>
              <h3>Extracted content</h3>
              {extracted}
            </div>
          </div>
        </section>
        """)

    write_csv(
        OUTPUT / "manual_review_queue.csv",
        review_rows,
        [
            "sample_id",
            "review_type",
            "document_id",
            "page_number",
            "table_id",
            "status",
            "notes"
        ]
    )

    report = """
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <title>DocuMind AI - Processing QA</title>
    <style>
      body {
        background: #10151e;
        color: #e2e8f0;
        font-family: Arial, sans-serif;
        margin: 30px;
      }
      h1, h2, h3 { color: #38bdf8; }
      section {
        background: #1e293b;
        padding: 20px;
        margin: 24px 0;
        border-radius: 12px;
      }
      .comparison {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 24px;
      }
      img { width: 100%; }
      table {
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
        overflow-wrap: anywhere;
      }
      td {
        border: 1px solid #64748b;
        padding: 8px;
      }
      pre {
        white-space: pre-wrap;
        overflow-wrap: anywhere;
      }
    </style>
    </head>
    <body>
    <h1>DOCUMIND AI | Document Processing QA</h1>
    <p>Compare extracted content against the original
    document. Manual verification is pending.</p>
    """

    report += "\n".join(sections)
    report += "</body></html>"

    (OUTPUT / "qa_review_dashboard.html").write_text(
        report, encoding="utf-8"
    )

    return len(review_rows)


def main():

    start = time.perf_counter()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Do not overwrite existing manual review decisions.
    if (OUTPUT / "manual_review_queue.csv").exists():
        raise SystemExit(
            "Existing manual review queue found. "
            "Preserve it before rerunning Step 09."
        )

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 09 - DOCUMENT PROCESSING QA")
    print("=" * 60)

    native = read_jsonl(
        DATA / "pages_native.jsonl"
    )

    enriched = read_jsonl(
        DATA / "pages_enriched.jsonl"
    )

    tables = read_jsonl(
        DATA / "tables.jsonl"
    )

    metadata = read_jsonl(
        DATA / "document_metadata.jsonl"
    )

    with VALIDATED.open(
        "r", encoding="utf-8-sig"
    ) as f:
        documents_list = list(csv.DictReader(f))

    with STEP08.open("r", encoding="utf-8-sig") as f:
        upstream = json.load(f)

    documents = {
        row["document_id"]: row
        for row in documents_list
    }

    native_map = {
        row["page_id"]: row
        for row in native
    }

    enriched_map = {
        row["page_id"]: row
        for row in enriched
    }

    table_map = {
        row["table_id"]: row
        for row in tables
    }

    print("\nChecking upstream results...")

    check(
        upstream.get("stage_passed") is True,
        "upstream_step08_passed"
    )

    check(
        len(native) == upstream["expected_pages"],
        "native_page_coverage"
    )

    check(
        len(enriched) == upstream["processed_pages"],
        "enriched_page_coverage"
    )

    check(
        len(tables) == upstream["table_candidates"],
        "table_count_consistency"
    )

    check(
        len(documents) == len(documents_list),
        "duplicate_document_ids"
    )

    check(
        len(native_map) == len(native),
        "duplicate_native_page_ids"
    )

    check(
        len(enriched_map) == len(enriched),
        "duplicate_enriched_page_ids"
    )

    check(
        len(table_map) == len(tables),
        "duplicate_table_ids"
    )

    check(
        set(native_map) == set(enriched_map),
        "page_id_alignment"
    )

    metadata_ids = [
        row["document_id"]
        for row in metadata
    ]

    check(
        len(metadata_ids) == len(documents)
        and set(metadata_ids) == set(documents),
        "metadata_document_alignment"
    )

    print("Checking source document integrity...")

    verified_hashes = 0

    page_counts = Counter(
        row["document_id"]
        for row in enriched
    )

    for doc_id, row in documents.items():

        path = ROOT / row["validated_path"]

        if not path.is_file():
            check(False, "missing_source_pdf", doc_id)
            continue

        same_hash = (
            calculate_sha256(path).lower()
            == row["sha256"].lower()
        )

        check(
            same_hash,
            "source_hash_match",
            doc_id
        )

        verified_hashes += int(same_hash)

        expected_count = int(row["page_count"])

        check(
            page_counts[doc_id] == expected_count,
            "document_page_coverage",
            doc_id
        )

        with pymupdf.open(path) as pdf:
            check(
                pdf.page_count == expected_count,
                "source_pdf_page_count",
                doc_id
            )

        actual_page_numbers = [
            int(p["page_number"])
            for p in enriched
            if p["document_id"] == doc_id
        ]

        check(
            sorted(actual_page_numbers)
            == list(range(1, expected_count + 1)),
            "document_page_number_alignment",
            doc_id
        )

    print("Checking text preservation and OCR...")

    unchanged = 0
    ocr_candidates = []
    ocr_found = 0

    for page in enriched:

        page_id = page["page_id"]
        doc_id = page["document_id"]

        original = native_map.get(page_id)

        check(
            doc_id in documents,
            "unknown_page_document",
            page_id
        )

        if original is None:
            continue

        preserved = (
            original["text"] == page["text"]
        )

        check(
            preserved,
            "native_text_preserved",
            page_id
        )

        unchanged += int(preserved)

        for field in [
            "document_id",
            "page_number",
            "source_url",
            "source_sha256"
        ]:
            check(
                original.get(field) == page.get(field),
                f"provenance_{field}",
                page_id
            )

        if doc_id in documents:
            check(
                str(page.get("source_sha256", "")).lower()
                == documents[doc_id]["sha256"].lower(),
                "page_source_hash",
                page_id
            )

        if original.get("ocr_candidate"):

            ocr_candidates.append(page)

            if (page.get("ocr_text") or "").strip():
                ocr_found += 1

    check(
        len(ocr_candidates)
        == upstream["ocr_candidate_pages"],
        "ocr_candidate_count"
    )

    check(
        ocr_found == upstream["ocr_text_found_pages"],
        "ocr_text_found_count"
    )

    print("Checking table structures...")

    tables_by_page = defaultdict(list)
    tables_by_document = defaultdict(list)

    valid_table_count = 0

    for table in tables:

        table_id = table["table_id"]
        page_id = table["page_id"]

        before = len(issues)

        page = enriched_map.get(page_id)

        check(
            page is not None,
            "table_source_page_exists",
            table_id
        )

        if page is not None:
            for field in [
                "document_id",
                "page_number",
                "source_url"
            ]:
                check(
                    table.get(field) == page.get(field),
                    f"table_{field}_alignment",
                    table_id
                )

        rows = table["row_count"]
        columns = table["column_count"]
        cells = table["cells"]

        check(
            isinstance(rows, int)
            and isinstance(columns, int)
            and rows > 0
            and columns > 0,
            "table_dimensions",
            table_id
        )

        check(
            isinstance(cells, list)
            and len(cells) == rows
            and all(
                isinstance(row, list)
                and len(row) == columns
                and all(
                    cell is None or isinstance(cell, str)
                    for cell in row
                )
                for row in cells
            ),
            "table_cell_structure",
            table_id
        )

        check(
            valid_bbox(table.get("bbox")),
            "table_bounding_box",
            table_id
        )

        tables_by_page[page_id].append(table_id)

        tables_by_document[
            table["document_id"]
        ].append(table)

        valid_table_count += int(
            len(issues) == before
        )

    for page in enriched:

        page_id = page["page_id"]

        expected_ids = tables_by_page[page_id]
        actual_ids = page.get("table_ids", [])

        check(
            isinstance(actual_ids, list)
            and Counter(actual_ids)
            == Counter(expected_ids),
            "page_table_reference_alignment",
            page_id
        )

        check(
            page.get("table_count") == len(expected_ids),
            "page_table_count",
            page_id
        )

    pages_with_tables = sum(
        bool(ids)
        for ids in tables_by_page.values()
    )

    check(
        pages_with_tables
        == upstream["pages_with_tables"],
        "pages_with_tables_consistency"
    )

    write_csv(
        OUTPUT / "qa_issues.csv",
        issues,
        ["check", "reference"]
    )

    structural_passed = len(issues) == 0

    manual_samples = 0

    if structural_passed:

        print("Creating manual QA review samples...")

        samples = [
            ("OCR", page)
            for page in ocr_candidates
        ]

        selected_tables = {}

        # One representative candidate per document.
        for doc_id, candidates in sorted(
            tables_by_document.items()
        ):
            candidates = sorted(
                candidates,
                key=lambda t: (
                    t["page_number"],
                    t["table_id"]
                )
            )

            table = candidates[len(candidates) // 2]

            selected_tables[
                table["table_id"]
            ] = table

        if tables:

            # Additional first and largest candidates.
            first = tables[0]

            largest = max(
                tables,
                key=lambda t: (
                    t["row_count"] * t["column_count"]
                )
            )

            for table in [first, largest]:
                selected_tables[
                    table["table_id"]
                ] = table

        samples.extend(
            ("TABLE", table)
            for table in selected_tables.values()
        )

        manual_samples = create_review(
            samples,
            documents,
            enriched_map
        )

    summary = {
        "project": "DocuMind AI",
        "step": 9,
        "documents": len(documents),
        "verified_source_hashes": verified_hashes,
        "metadata_records": len(metadata),
        "native_pages": len(native),
        "enriched_pages": len(enriched),
        "native_text_unchanged_pages": unchanged,
        "ocr_candidate_pages": len(ocr_candidates),
        "ocr_text_found_pages": ocr_found,
        "table_candidates": len(tables),
        "structurally_valid_tables": valid_table_count,
        "pages_with_tables": pages_with_tables,
        "integrity_issues": len(issues),
        "structural_qa_passed": structural_passed,
        "manual_review_samples": manual_samples,
        "manual_review_completed": False,
        "qa_status": (
            "MANUAL REVIEW PENDING"
            if structural_passed
            else "INTEGRITY CHECK FAILED"
        ),
        "scope": (
            "Structural integrity and source traceability. "
            "OCR and table semantic accuracy require "
            "manual verification."
        ),
        "processing_seconds": round(
            time.perf_counter() - start, 2
        )
    }

    (OUTPUT / "document_qa_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("STEP 09 DOCUMENT QA SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nOutputs saved:", OUTPUT)

    if structural_passed:
        print("STEP 09 AUTOMATED QA FINISHED")
        print("MANUAL REVIEW PENDING")
    else:
        print("STEP 09 QA FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()