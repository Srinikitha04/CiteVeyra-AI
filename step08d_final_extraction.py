
import argparse
import csv
import hashlib
import html
import json
import math
import sys
import time
import unicodedata

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "src"))

from documind.ocr_tables import (
    configure_tesseract,
    run_controlled_tests
)


EXPECTED_DOCUMENTS = 15
EXPECTED_PAGES = 2302
EXPECTED_BASELINE_TABLES = 1942


HOLDOUT_PAGES = [
    ("DOC014", 23),
    ("DOC002", 3),
    ("DOC008", 489),
    ("DOC001", 30),
    ("DOC008", 366),
    ("DOC012", 18),
    ("DOC010", 27),
    ("DOC011", 45),
    ("DOC009", 205),
    ("DOC004", 31),
    ("DOC015", 51),
    ("DOC007", 12),
    ("DOC009", 18),
    ("DOC011", 54),
    ("DOC005", 77),
    ("DOC014", 68),
    ("DOC004", 20),
    ("DOC006", 30),
    ("DOC012", 13),
    ("DOC006", 127)
]


REVIEW_NOTES = {
    "H001": "Known diagram false positive.",
    "H002": "No formal table expected.",
    "H003": "Columns improved from 12 to 4.",
    "H004": "No formal table expected.",
    "H005": "No formal table expected.",
    "H006": "Columns improved from 12 to 4.",
    "H007": "Columns improved from 12 to 4.",
    "H008": "No formal table expected.",
    "H009": "Unicode corruption detected.",
    "H010": "Prose glossary.",
    "H011": "Columns improved from 6 to 2.",
    "H012": "No formal table expected.",
    "H013": "Boxed prose.",
    "H014": "Two-column acronym list.",
    "H015": "Columns improved from 12 to 4.",
    "H016": "Vertical glossary.",
    "H017": "Columns improved from 9 to 3.",
    "H018": "Columns improved from 5 to 2; decorative row.",
    "H019": "No formal table expected.",
    "H020": "Borderless glossary not extracted."
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    with path.open(
        encoding="utf-8-sig"
    ) as file:
        return json.load(file)


def read_jsonl(path):

    with path.open(
        encoding="utf-8-sig"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def save_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(file, record):

    file.write(
        json.dumps(
            record,
            ensure_ascii=False,
            allow_nan=False
        ) + "\n"
    )


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def page_key(record):

    return (
        str(record["document_id"]),
        int(record["page_number"])
    )


def unique_map(records, key_function, label):

    result = {}

    for record in records:

        key = key_function(record)

        require(
            key not in result,
            f"Duplicate {label}: {key}"
        )

        result[key] = record

    return result


def suspicious_character_count(text):

    return sum(

        character == "\ufffd"

        or unicodedata.category(character) == "Co"

        for character in (text or "")
    )


def source_path(record):

    path = Path(
        record["validated_path"]
    )

    if not path.is_absolute():
        path = ROOT / path

    require(
        path.is_file(),
        f"Missing PDF: {path}"
    )

    return path


def extract_strict_tables(page):

    # Exact extraction settings used in Step 08C.

    finder = page.find_tables(
        strategy="lines_strict",
        use_layout=False,
        edge_min_length=3
    )

    results = []

    for number, table in enumerate(
        finder.tables,
        start=1
    ):

        results.append({

            "table_number": number,

            "bbox": [
                float(value)
                for value in table.bbox
            ],

            "row_count": int(table.row_count),

            "column_count": int(table.col_count),

            "cells": table.extract()
        })

    return results


def compare_payloads(first, second):

    def simplify(records):

        return [

            (
                record["row_count"],
                record["column_count"],
                record["cells"]
            )

            for record in records
        ]

    return simplify(first) == simplify(second)


def inspect_table(table):

    rows = table["row_count"]
    columns = table["column_count"]
    cells = table["cells"]
    bbox = table["bbox"]

    structure_valid = (

        rows > 0

        and columns > 0

        and len(cells) == rows

        and all(

            isinstance(row, list)

            and len(row) == columns

            for row in cells
        )

        and all(

            cell is None

            or isinstance(cell, str)

            for row in cells

            for cell in row
        )
    )

    bbox_valid = (

        len(bbox) == 4

        and all(
            math.isfinite(value)
            for value in bbox
        )

        and bbox[0] < bbox[2]

        and bbox[1] < bbox[3]
    )

    flags = []

    if not structure_valid or not bbox_valid:

        flags.append(
            "INVALID_STRUCTURE"
        )

    bad_characters = sum(

        suspicious_character_count(cell)

        for row in cells

        for cell in row
    )

    empty_rows = sum(

        not any(
            (cell or "").strip()
            for cell in row
        )

        for row in cells
    )

    if bad_characters:

        flags.append(
            "SUSPICIOUS_UNICODE"
        )

    if empty_rows:

        flags.append(
            "EMPTY_OR_DECORATIVE_ROWS"
        )

    if rows < 2 or columns < 2:

        flags.append(
            "SMALL_OR_SINGLE_COLUMN_CANDIDATE"
        )

    return (
        flags,
        bad_characters,
        empty_rows
    )


def load_validation_manifest():

    return unique_map(

        read_csv(

            OUTPUTS
            / "document_validation"
            / "validated_documents.csv"

        ),

        lambda record: record["document_id"],

        "validated document"
    )


def load_holdout():

    records = unique_map(

        read_jsonl(

            OUTPUTS
            / "unseen_page_testing"
            / "unseen_comparison_records.jsonl"
        ),

        page_key,

        "holdout page"
    )

    require(
        len(records) == 20,
        "Expected 20 Step 08C samples."
    )

    for number, key in enumerate(
        HOLDOUT_PAGES,
        start=1
    ):

        require(

            key in records

            and records[key]["sample_id"]
            == f"H{number:03d}",

            f"Unexpected reviewed sample: {key}"
        )

    return records


def run_final_tests():

    print("\nRUNNING PREVIOUS CONTROLLED TESTS")

    configure_tesseract()

    previous_tests = run_controlled_tests()

    require(

        isinstance(previous_tests, dict)

        and bool(previous_tests)

        and all(
            value is True
            for value in previous_tests.values()
        ),

        "Previous Step 08 controlled tests failed."
    )

    print("\nREAL DOCUMENT REGRESSION TESTS")

    manifest = load_validation_manifest()

    holdout = load_holdout()

    # These samples were previously reviewed.
    # They are regression fixtures, not new holdout data.

    fixtures = [

        {
            "sample_id": "H017",
            "document_id": "DOC004",
            "page_number": 20,
            "expected_rows": 23,
            "expected_columns": 3,

            "expected_cells": [

                (0, 0, "Function"),

                (0, 1, "Category"),

                (0, 2, "Category Identifier"),

                (1, 2, "GV.OC"),

                (22, 2, "RC.CO")
            ]
        },

        {
            "sample_id": "H011",
            "document_id": "DOC015",
            "page_number": 51,
            "expected_rows": 13,
            "expected_columns": 2,

            "expected_cells": [

                (0, 0, "Register Element"),

                (0, 1, "Notional Example"),

                (1, 1, "1"),

                (2, 0, "Priority"),

                (2, 1, "5"),

                (12, 1, "Open")
            ]
        }
    ]

    tests = {

        f"step08_{name}": value

        for name, value in previous_tests.items()
    }

    for fixture in fixtures:

        sample_id = fixture["sample_id"]

        document_id = fixture["document_id"]

        page_number = fixture["page_number"]

        path = source_path(
            manifest[document_id]
        )

        require(

            calculate_sha256(path).lower()

            == manifest[document_id]["sha256"].lower(),

            f"Regression source hash mismatch: {document_id}"
        )

        with pymupdf.open(path) as document:

            tables = extract_strict_tables(
                document[page_number - 1]
            )

        structure_pass = (

            len(tables) == 1

            and tables[0]["row_count"]
            == fixture["expected_rows"]

            and tables[0]["column_count"]
            == fixture["expected_columns"]
        )

        cells_pass = False

        if structure_pass:

            cells = tables[0]["cells"]

            cells_pass = all(

                " ".join(
                    (cells[row][column] or "").split()
                ) == expected

                for row, column, expected
                in fixture["expected_cells"]
            )

        reproduction_pass = compare_payloads(

            tables,

            holdout[
                (document_id, page_number)
            ]["strict_tables"]
        )

        print(
            sample_id,
            "detected tables:",
            len(tables)
        )

        print(

            "Detected dimensions:",

            [
                (
                    table["row_count"],
                    table["column_count"]
                )

                for table in tables
            ]
        )

        tests[
            f"{sample_id}_strict_structure"
        ] = structure_pass

        tests[
            f"{sample_id}_strict_cells"
        ] = cells_pass

        tests[
            f"{sample_id}_regression_match"
        ] = reproduction_pass

    tests["private_use_character_detection"] = (

        suspicious_character_count(

            "configura\ue000on"

        ) == 1
    )

    tests["replacement_character_detection"] = (

        suspicious_character_count(

            "test\ufffd"

        ) == 1
    )

    tests["normal_unicode_preserved"] = (

        suspicious_character_count(

            "Correct — café √"

        ) == 0
    )

    test_table = {

        "row_count": 2,

        "column_count": 2,

        "bbox": [0, 0, 10, 10],

        "cells": [
            ["A", "B"],
            ["", None]
        ]
    }

    tests["empty_row_detection"] = (

        "EMPTY_OR_DECORATIVE_ROWS"

        in inspect_table(test_table)[0]
    )

    print("\nFINAL TEST RESULTS")

    for name, passed in tests.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status} - {name}")

    require(

        all(tests.values()),

        "Required tests failed. Full processing stopped."
    )

    return tests


def load_upstream_data():

    manifest = load_validation_manifest()

    native = unique_map(

        read_jsonl(
            DATA / "pages_native.jsonl"
        ),

        page_key,

        "native page"
    )

    legacy = unique_map(

        read_jsonl(
            DATA / "pages_enriched.jsonl"
        ),

        page_key,

        "legacy enriched page"
    )

    baseline_tables = read_jsonl(

        DATA / "tables.jsonl"
    )

    baseline_by_page = defaultdict(list)

    for table in baseline_tables:

        baseline_by_page[
            page_key(table)
        ].append(table)

    holdout = load_holdout()

    qa = read_json(

        OUTPUTS
        / "document_processing_qa"
        / "document_qa_final_summary.json"
    )

    require(

        qa.get("structural_qa_passed") is True

        and qa.get("qa_workflow_completed") is True,

        "Step 09 QA workflow is incomplete."
    )

    require(

        len(manifest) == EXPECTED_DOCUMENTS,

        "Unexpected document count."
    )

    require(

        len(native) == EXPECTED_PAGES

        and native.keys() == legacy.keys(),

        "Native/enriched page coverage mismatch."
    )

    require(

        len(baseline_tables)
        == EXPECTED_BASELINE_TABLES,

        "Unexpected Step 08 table count."
    )

    expected_pages = {

        (document_id, page_number)

        for document_id, record in manifest.items()

        for page_number in range(

            1,

            int(record["page_count"]) + 1
        )
    }

    require(

        set(native) == expected_pages,

        "Source page coverage mismatch."
    )

    require(

        set(baseline_by_page).issubset(native),

        "Legacy table references unknown page."
    )

    require(

        len({

            record["page_id"]

            for record in native.values()

        }) == EXPECTED_PAGES,

        "Duplicate native page IDs."
    )

    require(

        len({

            record["table_id"]

            for record in baseline_tables

        }) == len(baseline_tables),

        "Duplicate baseline table IDs."
    )

    for key, record in native.items():

        require(

            isinstance(record["text"], str)

            and record["text"] == legacy[key]["text"]

            and record["page_id"] == legacy[key]["page_id"],

            f"Native data mismatch: {key}"
        )

        require(

            int(legacy[key]["table_count"])

            == len(baseline_by_page[key]),

            f"Baseline table count mismatch: {key}"
        )

    improvement = read_jsonl(

        OUTPUTS
        / "extraction_improvement"
        / "comparison_records.jsonl"
    )

    review_queue = unique_map(

        read_csv(

            OUTPUTS
            / "document_processing_qa"
            / "manual_review_queue.csv"
        ),

        lambda record: record["sample_id"],

        "QA sample"
    )

    require(

        page_key(review_queue["S004"])

        == ("DOC014", 71),

        "S004 OCR page identity mismatch."
    )

    enhanced = [

        record

        for record in improvement

        if record.get("sample_id") == "S004"

        and record.get("method") == "enhanced_300dpi"
    ]

    require(

        len(enhanced) == 1,

        "Enhanced OCR record unavailable."
    )

    enhanced = enhanced[0]

    require(

        bool(enhanced.get("text"))

        and bool(enhanced.get("anchor_checks"))

        and all(

            value is True

            for value in enhanced[
                "anchor_checks"
            ].values()
        )

        and enhanced["anchor_checks"].get("XSS") is True,

        "Enhanced S004 OCR verification failed."
    )

    ocr_candidates = {

        key

        for key, record in native.items()

        if record.get("ocr_candidate") is True
    }

    require(

        ocr_candidates == {

            ("DOC001", 1),

            ("DOC001", 48),

            ("DOC003", 1),

            ("DOC014", 71)
        },

        "Unexpected OCR candidate set."
    )

    require(

        all(

            isinstance(
                legacy[key].get("ocr_text"),
                str
            )

            and legacy[key]["ocr_text"].strip()

            for key in ocr_candidates
        ),

        "Previous OCR text missing."
    )

    print("\nVerifying all source hashes...")

    paths = {}

    for document_id, record in sorted(
        manifest.items()
    ):

        path = source_path(record)

        digest = calculate_sha256(path)

        require(

            digest.lower() == record["sha256"].lower(),

            f"Source hash mismatch: {document_id}"
        )

        with pymupdf.open(path) as document:

            require(

                len(document) == int(record["page_count"]),

                f"PDF page count mismatch: {document_id}"
            )

        for page_number in range(

            1,

            int(record["page_count"]) + 1
        ):

            require(

                native[
                    (document_id, page_number)
                ]["source_sha256"].lower()

                == digest.lower(),

                f"Native source hash mismatch: {document_id}"
            )

        paths[document_id] = path

    print("Verified sources:", len(paths))

    return (

        manifest,

        native,

        legacy,

        baseline_tables,

        baseline_by_page,

        holdout,

        enhanced,

        paths
    )


def escape(value):

    return html.escape(str(value))


def dimensions(records):

    return "; ".join(

        f'{record["row_count"]} x {record["column_count"]}'

        for record in records
    )


def create_dashboard(
    output,
    summary,
    document_metrics,
    samples
):

    card_values = [

        ("Documents", summary["documents"]),

        ("Pages", summary["processed_pages"]),

        (
            "Baseline tables",
            summary["baseline_table_candidates"]
        ),

        (
            "Strict tables",
            summary["strict_table_candidates"]
        ),

        (
            "Preserved pages",
            summary["native_text_unchanged_pages"]
        ),

        (
            "Flagged candidates",
            summary["flagged_table_candidates"]
        )
    ]

    cards = "".join(

        f"""
        <div class="card">
            <span>{escape(label)}</span>
            <strong>{escape(value)}</strong>
        </div>
        """

        for label, value in card_values
    )

    rows = ""

    for record in document_metrics:

        rows += f"""
        <tr>
            <td>{escape(record["document_id"])}</td>
            <td>{record["pages"]}</td>
            <td>{record["baseline_candidates"]}</td>
            <td>{record["strict_candidates"]}</td>
            <td>{record["flagged_candidates"]}</td>
            <td>{record["native_unicode_flagged_pages"]}</td>
        </tr>
        """

    sections = ""

    for sample in samples:

        sample_id = escape(sample["sample_id"])

        sections += f"""
        <section>

            <h2>
                {sample_id} |
                {escape(sample["document_id"])} |
                Page {sample["page_number"]}
            </h2>

            <p>
                {escape(sample["visual_review_note"])}
            </p>

            <p>
                Baseline:
                {escape(sample["baseline_dimensions"] or "None")}
                |
                Strict:
                {escape(sample["strict_dimensions"] or "None")}
            </p>

            <p>
                Regression match:
                {escape(sample["holdout_match"])}
            </p>

            <div class="comparison">

                <div>

                    <h3>Original PDF</h3>

                    <a href="previews/{sample_id}.png">

                        <img
                            loading="lazy"
                            src="previews/{sample_id}.png"
                            alt="Original document page"
                        >

                    </a>

                </div>

                <div>

                    <h3>Extracted table candidates</h3>

                    <pre>{escape(sample["preview_text"])}</pre>

                </div>

            </div>

        </section>
        """

    status = (

        "EXECUTION AND INTEGRITY PASSED"

        if summary["stage_passed"]

        else "REVIEW REQUIRED"
    )

    dashboard = f"""
    <!DOCTYPE html>
    <html lang="en">

    <head>

    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1"
    >

    <title>DocuMind AI | Final Extraction</title>

    <style>

    * {{
        box-sizing: border-box;
    }}

    body {{
        max-width: 1500px;
        margin: auto;
        padding: 30px;
        background: #131922;
        color: #e3edf4;
        font-family: Arial, sans-serif;
    }}

    h1,h2,h3 {{
        color: #5cc8ea;
    }}

    .grid {{
        display: grid;
        grid-template-columns:
            repeat(auto-fit,minmax(160px,1fr));
        gap: 15px;
    }}

    .card,section {{
        background: #202b3b;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 20px;
    }}

    .card span {{
        display: block;
        color: #a6c1d1;
        margin-bottom: 10px;
    }}

    .card strong {{
        font-size: 28px;
    }}

    table {{
        border-collapse: collapse;
        width: 100%;
        margin-bottom: 25px;
    }}

    th,td {{
        padding: 10px;
        text-align: left;
        border-bottom: 1px solid #3d5060;
    }}

    th {{
        color: #5cc8ea;
    }}

    .comparison {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
    }}

    img {{
        width: 100%;
        height: auto;
    }}

    pre {{
        white-space: pre-wrap;
        overflow-wrap: anywhere;
        max-height: 650px;
        overflow: auto;
        font-size: 13px;
    }}

    .notice {{
        background: #302c28;
        padding: 15px;
        border-left: 4px solid #e6a44f;
    }}

    @media(max-width:800px) {{

        .comparison {{
            grid-template-columns: 1fr;
        }}

    }}

    </style>

    </head>

    <body>

    <h1>
        DOCUMIND AI | Final Extraction Pipeline
    </h1>

    <p>{status}</p>

    <div class="grid">
        {cards}
    </div>

    <p class="notice">

        Candidate counts are not accuracy measurements.
        Native text is preserved.
        Unverified OCR and table cells are excluded
        as standalone RAG evidence.

    </p>

    <h2>Document-level extraction comparison</h2>

    <table>

    <thead>

    <tr>
        <th>Document</th>
        <th>Pages</th>
        <th>Baseline</th>
        <th>Strict</th>
        <th>Flagged</th>
        <th>Native Unicode-flagged Pages</th>
    </tr>

    </thead>

    <tbody>
        {rows}
    </tbody>

    </table>

    <h2>Reviewed sample comparison</h2>

    {sections}

    </body>

    </html>
    """

    (
        output / "final_extraction_dashboard.html"
    ).write_text(

        dashboard,

        encoding="utf-8"
    )


def main():

    start_time = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 08D - FINAL EXTRACTION PIPELINE")
    print("=" * 60)

    print(
        "PyMuPDF version:",
        getattr(pymupdf, "__version__", "unknown")
    )

    tests = run_final_tests()

    (

        manifest,

        native,

        legacy,

        baseline_tables,

        baseline_by_page,

        holdout,

        enhanced,

        paths

    ) = load_upstream_data()

    # Fresh output directory for every execution.

    output = (

        OUTPUTS

        / "extraction_final"

        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    previews = output / "previews"

    previews.mkdir()

    pages_path = (

        output / "pages_enriched_v3.jsonl"
    )

    tables_path = (

        output / "tables_v3.jsonl"
    )

    print("\nOutputs directory:", output)

    counters = Counter()

    document_metrics = []

    page_metrics = []

    samples = []

    failures = []

    print("\nReprocessing all PDF pages...\n")

    with pages_path.open(
        "w",
        encoding="utf-8"
    ) as page_file, tables_path.open(
        "w",
        encoding="utf-8"
    ) as table_file:

        for document_id, path in sorted(
            paths.items()
        ):

            document_counter = Counter()

            with pymupdf.open(path) as document:

                for index in range(len(document)):

                    page_number = index + 1

                    key = (
                        document_id,
                        page_number
                    )

                    page = document[index]

                    base = native[key]

                    previous = legacy[key]

                    sample = holdout.get(key)

                    baseline_count = len(
                        baseline_by_page[key]
                    )

                    try:

                        tables = extract_strict_tables(page)

                        scan_status = "COMPLETED"

                    except Exception as error:

                        tables = []

                        scan_status = "FAILED"

                        failures.append({

                            "page_id": base["page_id"],

                            "operation": "table_scan",

                            "error": str(error)
                        })

                    holdout_match = None

                    if sample is not None:

                        holdout_match = (

                            scan_status == "COMPLETED"

                            and compare_payloads(

                                tables,

                                sample["strict_tables"]
                            )
                        )

                    table_ids = []

                    for table in tables:

                        (
                            flags,
                            bad_characters,
                            empty_rows
                        ) = inspect_table(table)

                        if (

                            sample is not None

                            and sample["sample_id"] == "H001"

                            and holdout_match
                        ):

                            flags.append(

                                "KNOWN_DIAGRAM_FALSE_POSITIVE"
                            )

                        table_id = (

                            f'{base["page_id"]}'

                            f'_V3_T{table["table_number"]:03d}'
                        )

                        if (
                            "KNOWN_DIAGRAM_FALSE_POSITIVE"
                            in flags
                        ):

                            status = "REJECTED_DIAGRAM"

                        elif flags:

                            status = "STRUCTURALLY_FLAGGED"

                        else:

                            status = "UNVERIFIED_CANDIDATE"

                        record = {

                            **table,

                            "table_id": table_id,

                            "document_id": document_id,

                            "page_id": base["page_id"],

                            "page_number": page_number,

                            "source_url": base["source_url"],

                            "source_sha256": base[
                                "source_sha256"
                            ],

                            "method": "lines_strict",

                            "quality_flags": flags,

                            "suspicious_character_count":
                                bad_characters,

                            "empty_row_count": empty_rows,

                            "validation_status": status,

                            "rag_evidence_enabled": False
                        }

                        write_jsonl(
                            table_file,
                            record
                        )

                        table_ids.append(table_id)

                        document_counter[
                            "strict_candidates"
                        ] += 1

                        document_counter[
                            "flagged_candidates"
                        ] += bool(flags)

                        counters[
                            "unicode_flagged_table_candidates"
                        ] += bool(bad_characters)

                        counters[
                            "empty_row_flagged_table_candidates"
                        ] += bool(empty_rows)

                        counters[
                            "known_diagram_candidates"
                        ] += (
                            "KNOWN_DIAGRAM_FALSE_POSITIVE"
                            in flags
                        )

                        counters[
                            "invalid_table_candidates"
                        ] += (
                            "INVALID_STRUCTURE"
                            in flags
                        )

                    # OCR selection based on earlier experiments.

                    is_ocr_candidate = (

                        base.get("ocr_candidate") is True
                    )

                    original_ocr = (

                        previous.get("ocr_text") or ""
                    )

                    selected_ocr = original_ocr

                    selected_method = (

                        "legacy_200dpi"

                        if is_ocr_candidate

                        else "not_applicable"
                    )

                    confidence = previous.get(

                        "ocr_mean_confidence"
                    )

                    if key == ("DOC014", 71):

                        selected_ocr = enhanced["text"]

                        selected_method = (

                            "previous_enhanced_300dpi"
                        )

                        confidence = None

                    if key == ("DOC001", 48):

                        ocr_status = "KNOWN_DOI_TEXT_DEFECT"

                    elif is_ocr_candidate:

                        ocr_status = "UNVERIFIED_OCR_CANDIDATE"

                    else:

                        ocr_status = "NOT_REQUIRED"

                    native_bad = suspicious_character_count(

                        base["text"]
                    )

                    record = {

                        **previous,

                        **base,

                        "native_unicode_suspicious_count":
                            native_bad,

                        "native_text_quality_status": (

                            "UNICODE_REVIEW_REQUIRED"

                            if native_bad

                            else "NOT_SEMANTICALLY_VERIFIED"
                        ),

                        "ocr_original_text":
                            original_ocr,

                        "ocr_text":
                            selected_ocr,

                        "ocr_word_count":
                            len(selected_ocr.split()),

                        "ocr_mean_confidence":
                            confidence,

                        "ocr_selected_method":
                            selected_method,

                        "ocr_quality_status":
                            ocr_status,

                        "ocr_rag_evidence_enabled":
                            False,

                        "table_scan_status":
                            scan_status,

                        "table_ids":
                            table_ids,

                        "table_count":
                            len(table_ids),

                        "legacy_table_ids":
                            previous.get("table_ids", []),

                        "legacy_table_count":
                            baseline_count,

                        "table_rag_evidence_enabled":
                            False,

                        "extraction_version": "v3"
                    }

                    write_jsonl(
                        page_file,
                        record
                    )

                    document_counter["pages"] += 1

                    document_counter[
                        "baseline_candidates"
                    ] += baseline_count

                    document_counter[
                        "native_unicode_flagged_pages"
                    ] += bool(native_bad)

                    counters[
                        "pages_with_strict_candidates"
                    ] += bool(table_ids)

                    counters[
                        "ocr_candidate_pages"
                    ] += is_ocr_candidate

                    counters[
                        "ocr_enhanced_selected_pages"
                    ] += (
                        selected_method
                        == "previous_enhanced_300dpi"
                    )

                    page_metrics.append({

                        "page_id": base["page_id"],

                        "document_id": document_id,

                        "page_number": page_number,

                        "baseline_candidates":
                            baseline_count,

                        "strict_candidates":
                            len(table_ids),

                        "native_unicode_suspicious_count":
                            native_bad,

                        "table_scan_status":
                            scan_status,

                        "ocr_selected_method":
                            selected_method,

                        "ocr_quality_status":
                            ocr_status
                    })

                    if sample is not None:

                        sample_id = sample["sample_id"]

                        try:

                            page.get_pixmap(

                                matrix=pymupdf.Matrix(
                                    1.35,
                                    1.35
                                )

                            ).save(

                                previews
                                / f"{sample_id}.png"
                            )

                        except Exception as error:

                            failures.append({

                                "page_id": base["page_id"],

                                "operation": "preview",

                                "error": str(error)
                            })

                        samples.append({

                            "sample_id": sample_id,

                            "document_id": document_id,

                            "page_number": page_number,

                            "page_id": base["page_id"],

                            "baseline_dimensions":
                                dimensions(
                                    sample["baseline_tables"]
                                ),

                            "strict_dimensions":
                                dimensions(tables),

                            "holdout_match":
                                holdout_match,

                            "visual_review_note":
                                REVIEW_NOTES[sample_id],

                            "preview_text":
                                json.dumps(

                                    [
                                        table["cells"]
                                        for table in tables
                                    ],

                                    ensure_ascii=False,

                                    indent=2

                                )[:30000]
                        })

            metrics = {

                "document_id": document_id,

                **{

                    name: document_counter[name]

                    for name in [

                        "pages",

                        "baseline_candidates",

                        "strict_candidates",

                        "flagged_candidates",

                        "native_unicode_flagged_pages"
                    ]
                }
            }

            document_metrics.append(metrics)

            print(

                f"{document_id} | "

                f'{metrics["pages"]} pages | '

                f'Baseline={metrics["baseline_candidates"]} | '

                f'Strict={metrics["strict_candidates"]} | '

                f'Flagged={metrics["flagged_candidates"]}',

                flush=True
            )

    print("\nVerifying generated files...")

    final_pages = unique_map(

        read_jsonl(pages_path),

        page_key,

        "final page"
    )

    final_tables = read_jsonl(
        tables_path
    )

    final_table_map = unique_map(

        final_tables,

        lambda record: record["table_id"],

        "final table"
    )

    coverage = (

        final_pages.keys() == native.keys()
    )

    preserved = sum(

        record["text"] == native[key]["text"]

        for key, record in final_pages.items()
    )

    updated_fields = {

        "ocr_text",

        "ocr_word_count",

        "ocr_mean_confidence",

        "table_ids",

        "table_count",

        "table_scan_status"
    }

    native_fields_preserved = sum(

        all(

            record.get(field) == value

            for field, value in native[key].items()

            if field not in updated_fields
        )

        for key, record in final_pages.items()
    )

    linked_ids = [

        table_id

        for record in final_pages.values()

        for table_id in record["table_ids"]
    ]

    table_links_verified = (

        len(linked_ids)

        == len(set(linked_ids))

        == len(final_table_map)

        and set(linked_ids)
        == set(final_table_map)

        and all(

            record["table_count"]
            == len(record["table_ids"])

            and all(

                final_table_map[table_id]["page_id"]
                == record["page_id"]

                for table_id in record["table_ids"]
            )

            for record in final_pages.values()
        )
    )

    source_hashes_unchanged = all(

        calculate_sha256(path).lower()

        == manifest[document_id]["sha256"].lower()

        for document_id, path in paths.items()
    )

    gates_verified = (

        all(

            record["ocr_rag_evidence_enabled"] is False

            and record["table_rag_evidence_enabled"] is False

            for record in final_pages.values()
        )

        and all(

            record["rag_evidence_enabled"] is False

            for record in final_tables
        )
    )

    regression_matches = sum(

        sample["holdout_match"] is True

        for sample in samples
    )

    stage_passed = (

        not failures

        and coverage

        and preserved == EXPECTED_PAGES

        and native_fields_preserved == EXPECTED_PAGES

        and table_links_verified

        and source_hashes_unchanged

        and gates_verified

        and counters["invalid_table_candidates"] == 0

        and len(samples) == 20

        and regression_matches == 20
    )

    summary = {

        "project": "DocuMind AI",

        "step": "08D",

        "documents": len(paths),

        "expected_pages": EXPECTED_PAGES,

        "processed_pages": len(final_pages),

        "verified_source_hashes": (

            len(paths)

            if source_hashes_unchanged

            else None
        ),

        "source_hashes_unchanged":
            source_hashes_unchanged,

        "page_coverage_verified":
            coverage,

        "native_text_unchanged_pages":
            preserved,

        "native_fields_preserved_pages":
            native_fields_preserved,

        "baseline_table_candidates":
            len(baseline_tables),

        "strict_table_candidates":
            len(final_tables),

        "pages_with_strict_candidates":
            counters["pages_with_strict_candidates"],

        "flagged_table_candidates": sum(

            record["flagged_candidates"]

            for record in document_metrics
        ),

        "native_unicode_flagged_pages": sum(

            record["native_unicode_flagged_pages"]

            for record in document_metrics
        ),

        "unicode_flagged_table_candidates":
            counters[
                "unicode_flagged_table_candidates"
            ],

        "empty_row_flagged_table_candidates":
            counters[
                "empty_row_flagged_table_candidates"
            ],

        "known_diagram_candidates":
            counters[
                "known_diagram_candidates"
            ],

        "invalid_table_candidates":
            counters[
                "invalid_table_candidates"
            ],

        "ocr_candidate_pages":
            counters["ocr_candidate_pages"],

        "ocr_enhanced_selected_pages":
            counters[
                "ocr_enhanced_selected_pages"
            ],

        "ocr_recomputed_this_run": False,

        "holdout_samples_compared": len(samples),

        "holdout_matching_cell_payloads":
            regression_matches,

        "required_tests": tests,

        "previous_synthetic_strict_test_status": (

            "Failed on user environment; "
            "replaced for this corpus by real-PDF "
            "regression fixtures."
        ),

        "table_links_verified":
            table_links_verified,

        "evidence_gates_verified":
            gates_verified,

        "table_cell_retrieval_enabled": False,

        "ocr_retrieval_enabled": False,

        "failed_operations": len(failures),

        "independent_human_review_completed": False,

        "corpus_semantic_accuracy_validated": False,

        "stage_passed": stage_passed,

        "scope": (

            "Strict table extraction, OCR variant "
            "selection and evidence gating. "
            "Regression tests are not independent "
            "accuracy evaluation."
        ),

        "processing_seconds": round(

            time.perf_counter() - start_time,

            2
        )
    }

    samples.sort(

        key=lambda record: record["sample_id"]
    )

    save_csv(

        output / "document_metrics.csv",

        document_metrics,

        list(document_metrics[0])
    )

    save_csv(

        output / "page_metrics.csv",

        page_metrics,

        list(page_metrics[0])
    )

    sample_fields = [

        "sample_id",

        "document_id",

        "page_number",

        "page_id",

        "baseline_dimensions",

        "strict_dimensions",

        "holdout_match",

        "visual_review_note"
    ]

    save_csv(

        output / "holdout_review.csv",

        [

            {

                field: sample[field]

                for field in sample_fields
            }

            for sample in samples
        ],

        sample_fields
    )

    save_json(

        output / "processing_failures.json",

        failures
    )

    create_dashboard(

        output,

        summary,

        document_metrics,

        samples
    )

    save_json(

        output / "extraction_final_summary.json",

        summary
    )

    print("\n" + "=" * 60)
    print("STEP 08D FINAL EXTRACTION SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", output)

    if stage_passed:

        print("\nSTEP 08D EXECUTION FINISHED")

        return 0

    print("\nSTEP 08D INCOMPLETE - REVIEW REQUIRED")

    return 1


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--self-test",

        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            run_final_tests()

            print(
                "\nALL REQUIRED CHECKS PASSED"
            )

        else:

            sys.exit(main())

    except Exception as error:

        print(

            f"\nSTEP 08D STOPPED: {error}",

            file=sys.stderr
        )

        sys.exit(1)
