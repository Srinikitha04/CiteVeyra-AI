
import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
import unicodedata

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "outputs"
    / "extraction_final"
    / "run_20261224_171039_006034"
)

NATIVE = (
    ROOT
    / "data"
    / "processed"
    / "pages_native.jsonl"
)

EXPECTED_PAGES = 2302
EXPECTED_DOCS = 15


BOILERPLATE = re.compile(
    r"^This publication is available free of charge from:"
    r"(?:\s+https://doi\.org/\S+)?$",
    re.I
)

BIDI = set(
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069"
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def read_jsonl(path):

    with path.open(
        encoding="utf-8-sig"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def write_record(file, record):

    file.write(
        json.dumps(
            record,
            ensure_ascii=True,
            allow_nan=False
        ) + "\n"
    )


def sha_text(text):

    return hashlib.sha256(
        text.encode(
            "utf-8",
            errors="surrogatepass"
        )
    ).hexdigest()


def sha_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def unique_pages(records):

    result = {}

    for record in records:

        key = record["page_id"]

        require(
            key not in result,
            f"Duplicate page: {key}"
        )

        result[key] = record

    return result


def lines_of(text):

    return (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .split("\n")
    )


def normalize(line):

    line = unicodedata.normalize(
        "NFC",
        line
    )

    return re.sub(
        r"[ \t\u00a0]+",
        " ",
        line
    ).strip(" ")


def suspicious(line):

    return [

        f"U+{ord(character):04X}"

        for character in line

        if character == "\ufffd"

        or unicodedata.category(
            character
        ) in {"Co", "Cs"}

        or (

            unicodedata.category(character) == "Cc"

            and character != "\t"
        )

        or character in BIDI
    ]


def legacy_unicode_count(text):

    return sum(

        character == "\ufffd"

        or unicodedata.category(character) == "Co"

        for character in text
    )


def edges(lines):

    nonblank = [

        index

        for index, line in enumerate(lines)

        if normalize(line)
    ]

    return set(
        nonblank[:3]
        + nonblank[-3:]
    )


def learn_boilerplate(pages):

    hits = Counter()
    totals = Counter()

    for record in pages:

        document_id = record["document_id"]

        totals[document_id] += 1

        raw = lines_of(
            record["text"]
        )

        repeated = {

            normalize(raw[index])

            for index in edges(raw)

            if not suspicious(raw[index])

            and BOILERPLATE.fullmatch(
                normalize(raw[index])
            )
        }

        for line in repeated:

            hits[
                (document_id, line)
            ] += 1

    return {

        key

        for key, count in hits.items()

        if count >= 5

        and count / totals[key[0]] >= 0.30
    }


def preprocess(record, approved):

    raw = lines_of(
        record["text"]
    )

    edge_indexes = edges(raw)

    segments = []
    quarantine = []
    removed = []
    pending = []

    sparse = (
        record.get("ocr_candidate") is True
    )

    def flush():

        if pending:

            segments.append({

                "start_line":
                    pending[0][0],

                "end_line":
                    pending[-1][0],

                "text":
                    "\n".join(
                        text
                        for _, text in pending
                    )
            })

            pending.clear()

    blank = 0

    for index, original in enumerate(raw):

        line_number = index + 1

        flags = suspicious(original)

        cleaned = normalize(original)

        if flags or sparse:

            flush()

            if not cleaned and not flags:

                blank += 1

                continue

            quarantine.append({

                "line_number": line_number,

                "raw_line": original,

                "reason": (

                    "SUSPICIOUS_UNICODE_OR_CONTROL"

                    if flags

                    else "SPARSE_OCR_CANDIDATE"
                ),

                "codepoints": flags
            })

        elif not cleaned:

            flush()

            blank += 1

        elif (

            index in edge_indexes

            and (
                record["document_id"],
                cleaned
            ) in approved
        ):

            flush()

            removed.append({

                "line_number": line_number,

                "raw_line": original,

                "reason":
                    "REPEATED_APPROVED_EDGE_BOILERPLATE"
            })

        else:

            pending.append(
                (line_number, cleaned)
            )

    flush()

    eligible_line_numbers = [

        number

        for segment in segments

        for number in range(

            segment["start_line"],

            segment["end_line"] + 1
        )
    ]

    accounted = (

        eligible_line_numbers

        + [
            item["line_number"]
            for item in quarantine
        ]

        + [
            item["line_number"]
            for item in removed
        ]
    )

    nonempty_or_flagged = {

        index + 1

        for index, line in enumerate(raw)

        if normalize(line)
        or suspicious(line)
    }

    require(

        len(accounted) == len(set(accounted))

        and set(accounted) == nonempty_or_flagged,

        f"Line accounting failed: {record['page_id']}"
    )

    require(

        len(accounted) + blank == len(raw),

        "Line total mismatch."
    )

    require(

        all(

            not suspicious(
                segment["text"].replace("\n", "")
            )

            for segment in segments
        ),

        "Suspicious characters leaked into clean segments."
    )

    return (
        segments,
        quarantine,
        removed,
        blank
    )


def run_controlled_tests():

    def page(text, sparse=False):

        return {

            "page_id": "TEST_P0001",

            "document_id": "TEST",

            "text": text,

            "ocr_candidate": sparse,

            "ocr_text": "OCR must not leak"
        }

    segments, quarantine, removed, blank = preprocess(

        page(
            "Alpha  100\n"
            "configura\ue000on\n"
            "Beta\n\nGamma"
        ),

        set()
    )

    boilerplate = (

        "This publication is available free "
        "of charge from: https://doi.org/example"
    )

    repeated = [

        page(
            boilerplate
            + "\nBody "
            + str(index)
        )

        for index in range(6)
    ]

    approved = learn_boilerplate(repeated)

    s2, q2, r2, b2 = preprocess(

        page(
            boilerplate + "\nBody"
        ),

        approved
    )

    s3, q3, r3, b3 = preprocess(

        page(
            "Cover title",
            True
        ),

        set()
    )

    tests = {

        "unicode_nfc": (

            normalize("Cafe\u0301") == "Café"
        ),

        "numeric_and_symbol_preservation": (

            normalize("  SI-4(1)  5%  √  ")

            == "SI-4(1) 5% √"
        ),

        "private_use_quarantine": (

            len(quarantine) == 1

            and quarantine[0]["codepoints"]
            == ["U+E000"]
        ),

        "replacement_detection": (

            suspicious("x\ufffd")
            == ["U+FFFD"]
        ),

        "control_detection": (

            suspicious("a\x01")
            == ["U+0001"]
        ),

        "segments_not_joined_over_defect": (

            [
                item["text"]
                for item in segments
            ]

            == ["Alpha 100", "Beta", "Gamma"]
        ),

        "line_provenance": (

            [
                (
                    item["start_line"],
                    item["end_line"]
                )

                for item in segments
            ]

            == [(1, 1), (3, 3), (5, 5)]
        ),

        "approved_repeated_boilerplate": (

            len(r2) == 1

            and s2[0]["text"] == "Body"
        ),

        "single_occurrence_preserved": (

            preprocess(
                page(boilerplate),
                set()
            )[0][0]["text"]

            == boilerplate
        ),

        "sparse_ocr_excluded": (

            not s3

            and len(q3) == 1
        ),

        "hyphen_preserved": (

            normalize("non-") == "non-"
        ),

        "table_like_line_preserved": (

            normalize("Control  SI-1  √")

            == "Control SI-1 √"
        )
    }

    for name, passed in tests.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status} - {name}")

    require(

        all(tests.values()),

        "Preprocessing controlled tests failed."
    )

    return tests


def validate_inputs():

    summary = read_json(

        INPUT / "extraction_final_summary.json"
    )

    require(

        summary.get("stage_passed") is True

        and summary.get(
            "page_coverage_verified"
        ) is True

        and summary.get(
            "source_hashes_unchanged"
        ) is True,

        "Step 08D validation gate failed."
    )

    require(

        summary.get("ocr_retrieval_enabled") is False

        and summary.get(
            "table_cell_retrieval_enabled"
        ) is False,

        "Unexpected evidence policy."
    )

    native = unique_pages(

        read_jsonl(NATIVE)
    )

    enriched = unique_pages(

        read_jsonl(
            INPUT / "pages_enriched_v3.jsonl"
        )
    )

    require(

        native.keys() == enriched.keys()

        and len(native) == EXPECTED_PAGES,

        "Page coverage mismatch."
    )

    manifest_path = (

        ROOT

        / "outputs"

        / "document_validation"

        / "validated_documents.csv"
    )

    with manifest_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        manifest = list(
            csv.DictReader(file)
        )

    hashes = {}

    expected_keys = set()

    for record in manifest:

        document_id = record["document_id"]

        require(

            document_id not in hashes,

            "Duplicate document in manifest."
        )

        path = Path(
            record["validated_path"]
        )

        if not path.is_absolute():

            path = ROOT / path

        digest = sha_file(path)

        require(

            digest.lower()

            == record["sha256"].lower(),

            f"Source hash changed: {document_id}"
        )

        hashes[document_id] = digest

        expected_keys.update(

            (document_id, page_number)

            for page_number in range(

                1,

                int(record["page_count"]) + 1
            )
        )

    require(

        len(hashes) == EXPECTED_DOCS,

        "Unexpected source document count."
    )

    require(

        {

            (
                record["document_id"],
                int(record["page_number"])
            )

            for record in native.values()

        } == expected_keys,

        "Page identity mismatch."
    )

    for page_id, record in native.items():

        final_record = enriched[page_id]

        require(

            isinstance(record["text"], str)

            and record["text"] == final_record["text"],

            f"Native text changed: {page_id}"
        )

        for field in (

            "document_id",

            "page_number",

            "source_sha256",

            "source_url",

            "ocr_candidate"
        ):

            require(

                record[field] == final_record[field],

                f"Changed {field}: {page_id}"
            )

        require(

            record["source_sha256"].lower()

            == hashes[
                record["document_id"]
            ].lower(),

            f"Source hash mismatch: {page_id}"
        )

        require(

            final_record.get(
                "ocr_rag_evidence_enabled"
            ) is False

            and final_record.get(
                "table_rag_evidence_enabled"
            ) is False,

            f"Unexpected evidence eligibility: {page_id}"
        )

    return native, enriched, summary


def save_csv(path, rows):

    require(

        bool(rows),

        f"No rows for {path.name}"
    )

    with path.open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)


def create_dashboard(

    path,

    summary,

    documents,

    examples
):

    def escape(value):

        return html.escape(
            str(value),
            quote=True
        )

    card_values = [

        (
            "Pages",
            summary["processed_pages"]
        ),

        (
            "Eligible native pages",
            summary["eligible_pages"]
        ),

        (
            "Text segments",
            summary["eligible_segments"]
        ),

        (
            "Quarantined lines",
            summary["quarantined_lines"]
        ),

        (
            "Unicode flagged pages",
            summary["legacy_unicode_flagged_pages"]
        ),

        (
            "Source checks",
            summary["verified_source_hashes"]
        )
    ]

    cards = "".join(

        f"""
        <div class="card">
            {escape(label)}
            <strong>{escape(value)}</strong>
        </div>
        """

        for label, value in card_values
    )

    rows = "".join(

        "<tr>"

        + "".join(

            f"<td>{escape(value)}</td>"

            for value in document.values()
        )

        + "</tr>"

        for document in documents
    )

    headers = "".join(

        f"<th>{escape(key.replace('_', ' ').title())}</th>"

        for key in documents[0]
    )

    sections = ""

    for example in examples:

        sections += f"""

        <section>

            <h2>{escape(example["page_id"])}</h2>

            <p>{escape(example["note"])}</p>

            <div class="comparison">

                <div>

                    <h3>Original native text</h3>

                    <pre>{escape(example["raw"])}</pre>

                </div>

                <div>

                    <h3>Eligible cleaned text</h3>

                    <pre>{escape(example["clean"])}</pre>

                </div>

            </div>

        </section>
        """

    dashboard = f"""

    <!DOCTYPE html>

    <html lang="en">

    <head>

    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1"
    >

    <title>DocuMind AI | Text Preprocessing</title>

    <style>

    body {{

        background:#131922;

        color:#e3edf4;

        font:15px Arial,sans-serif;

        padding:28px;

        max-width:1450px;

        margin:auto;

    }}

    h1,h2,h3 {{

        color:#5cc8ea;

    }}

    .grid {{

        display:grid;

        grid-template-columns:
            repeat(auto-fit,minmax(160px,1fr));

        gap:12px;

    }}

    .card,section {{

        background:#202b3b;

        padding:18px;

        border-radius:12px;

        margin:10px 0;

    }}

    strong {{

        display:block;

        font-size:28px;

        margin-top:10px;

    }}

    table {{

        width:100%;

        border-collapse:collapse;

    }}

    td,th {{

        padding:10px;

        text-align:left;

        border-bottom:1px solid #3d5060;

    }}

    .comparison {{

        display:grid;

        grid-template-columns:1fr 1fr;

        gap:20px;

    }}

    pre {{

        white-space:pre-wrap;

        overflow-wrap:anywhere;

    }}

    @media(max-width:800px) {{

        .comparison {{

            grid-template-columns:1fr;

        }}

    }}

    </style>

    </head>

    <body>

    <h1>DOCUMIND AI | Text Preprocessing</h1>

    <p>

        Execution and line accounting passed.
        Native text candidates retain source provenance.
        Unverified OCR and table-cell evidence remain disabled.

    </p>

    <div class="grid">

        {cards}

    </div>

    <h2>Document-level preprocessing metrics</h2>

    <table>

        <thead>

            <tr>{headers}</tr>

        </thead>

        <tbody>

            {rows}

        </tbody>

    </table>

    <h2>Before and after comparison</h2>

    {sections}

    </body>

    </html>
    """

    path.write_text(

        dashboard,

        encoding="utf-8",

        errors="backslashreplace"
    )


def main():

    start_time = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 10 - TEXT PREPROCESSING")
    print("=" * 60)

    tests = run_controlled_tests()

    print("\nChecking source files and Step 08D policy...")

    native, enriched, upstream = validate_inputs()

    approved = learn_boilerplate(
        native.values()
    )

    output = (

        ROOT

        / "outputs"

        / "text_preprocessing"

        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True
    )

    stats = Counter()

    per_document = defaultdict(Counter)

    glyphs = Counter()

    duplicates = {}

    page_metrics = []

    examples = []

    example_groups = set()

    pages_path = (
        output / "pages_preprocessed.jsonl"
    )

    segments_path = (
        output / "preprocessing_segments.jsonl"
    )

    quarantine_path = (
        output / "quarantined_lines.jsonl"
    )

    removed_path = (
        output / "removed_boilerplate.jsonl"
    )

    print("\nProcessing native text...")

    with pages_path.open(
        "w",
        encoding="utf-8"
    ) as page_file, segments_path.open(
        "w",
        encoding="utf-8"
    ) as segment_file, quarantine_path.open(
        "w",
        encoding="utf-8"
    ) as quarantine_file, removed_path.open(
        "w",
        encoding="utf-8"
    ) as removed_file:

        ordered_pages = sorted(

            native.values(),

            key=lambda record: (

                record["document_id"],

                int(record["page_number"])
            )
        )

        for record in ordered_pages:

            document_id = record["document_id"]

            page_id = record["page_id"]

            (
                segments,
                quarantine,
                removed,
                blank
            ) = preprocess(
                record,
                approved
            )

            metadata = {

                field: record.get(field)

                for field in (

                    "document_id",

                    "page_id",

                    "page_number",

                    "printed_page_label",

                    "title",

                    "source_url",

                    "source_sha256"
                )
            }

            metadata["native_text_sha256"] = sha_text(

                record["text"]
            )

            segment_ids = []

            for number, segment in enumerate(

                segments,

                start=1
            ):

                segment_id = (

                    f"{page_id}_S{number:04}"
                )

                text_hash = sha_text(
                    segment["text"]
                )

                duplicate_of = duplicates.get(

                    text_hash
                )

                duplicates.setdefault(

                    text_hash,

                    segment_id
                )

                write_record(

                    segment_file,

                    {

                        **metadata,

                        **segment,

                        "segment_id": segment_id,

                        "duplicate_of": duplicate_of,

                        "evidence_type":
                            "native_text_candidate",

                        "table_cell_evidence_enabled": False,

                        "ocr_evidence_enabled": False
                    }
                )

                segment_ids.append(segment_id)

                stats["duplicate_segments"] += (

                    duplicate_of is not None
                )

            for item in quarantine:

                write_record(

                    quarantine_file,

                    {
                        **metadata,
                        **item
                    }
                )

                for codepoint in item["codepoints"]:

                    glyphs[

                        (document_id, codepoint)

                    ] += 1

            for item in removed:

                write_record(

                    removed_file,

                    {
                        **metadata,
                        **item
                    }
                )

            cleaned_text = "\n\n".join(

                segment["text"]

                for segment in segments
            )

            write_record(

                page_file,

                {

                    **metadata,

                    "text": cleaned_text,

                    "segment_ids":
                        segment_ids,

                    "segment_count":
                        len(segment_ids),

                    "quarantined_lines":
                        len(quarantine),

                    "removed_boilerplate_lines":
                        len(removed),

                    "eligible_native_text":
                        bool(segment_ids),

                    "ocr_rag_evidence_enabled":
                        False,

                    "table_rag_evidence_enabled":
                        False
                }
            )

            values = {

                "pages": 1,

                "eligible_pages":
                    int(bool(segment_ids)),

                "eligible_segments":
                    len(segment_ids),

                "quarantined_lines":
                    len(quarantine),

                "removed_boilerplate_lines":
                    len(removed),

                "legacy_unicode_flagged_pages": int(

                    legacy_unicode_count(
                        record["text"]
                    ) > 0
                ),

                "sparse_ocr_pages": int(

                    record.get(
                        "ocr_candidate"
                    ) is True
                ),

                "native_words": len(

                    record["text"].split()
                ),

                "eligible_words": len(

                    cleaned_text.split()
                ),

                "raw_lines": len(

                    lines_of(record["text"])
                ),

                "blank_lines": blank
            }

            values["eligible_lines"] = sum(

                segment["end_line"]

                - segment["start_line"]

                + 1

                for segment in segments
            )

            stats.update(values)

            per_document[
                document_id
            ].update(values)

            page_metrics.append({

                "page_id": page_id,

                "document_id": document_id,

                "page_number": record["page_number"],

                **values
            })

            group = (

                document_id,

                bool(quarantine)
            )

            if (

                len(examples) < 15

                and group not in example_groups
            ):

                example_groups.add(group)

                source_lines = lines_of(
                    record["text"]
                )

                index = (

                    quarantine[0]["line_number"] - 1

                    if quarantine

                    else 0
                )

                lower = max(0, index - 4)

                upper = min(

                    len(source_lines),

                    index + 8
                )

                nearby = [

                    segment["text"]

                    for segment in segments

                    if segment["start_line"] <= upper

                    and segment["end_line"] >= lower + 1
                ]

                examples.append({

                    "page_id": page_id,

                    "note": (

                        f"Quarantined lines: {len(quarantine)}; "

                        f"Retained segments: {len(segments)}"
                    ),

                    "raw": "\n".join(

                        source_lines[lower:upper]

                    )[:5000],

                    "clean": "\n\n".join(

                        nearby

                    )[:5000]

                    or "(No eligible text in this excerpt)"
                })

    print("\nVerifying written artifacts...")

    final_pages = unique_pages(

        read_jsonl(pages_path)
    )

    require(

        final_pages.keys() == native.keys(),

        "Written page coverage mismatch."
    )

    segment_records = read_jsonl(

        segments_path
    )

    segment_map = {}

    for segment in segment_records:

        segment_id = segment["segment_id"]

        require(

            segment_id not in segment_map,

            "Duplicate segment ID."
        )

        segment_map[segment_id] = segment

        require(

            not suspicious(

                segment["text"].replace("\n", "")
            ),

            "Flagged character leaked."
        )

    linked = []

    for page_id, record in final_pages.items():

        require(

            record["native_text_sha256"]

            == sha_text(
                native[page_id]["text"]
            ),

            "Native text identity mismatch."
        )

        require(

            record["ocr_rag_evidence_enabled"] is False

            and record["table_rag_evidence_enabled"] is False,

            "Evidence gate failed."
        )

        segments = [

            segment_map[segment_id]

            for segment_id in record["segment_ids"]
        ]

        require(

            all(

                segment["page_id"] == page_id

                for segment in segments
            ),

            "Segment page mismatch."
        )

        require(

            record["text"]

            == "\n\n".join(

                segment["text"]

                for segment in segments
            ),

            "Written text mismatch."
        )

        for segment in segments:

            originals = lines_of(

                native[page_id]["text"]
            )

            source_text = "\n".join(

                normalize(line)

                for line in originals[

                    segment["start_line"] - 1:

                    segment["end_line"]
                ]
            )

            require(

                segment["text"] == source_text,

                "Source line mapping mismatch."
            )

        linked.extend(
            record["segment_ids"]
        )

    require(

        len(linked)

        == len(set(linked))

        == len(segment_map),

        "Unlinked segments detected."
    )

    require(

        stats["legacy_unicode_flagged_pages"]

        == upstream["native_unicode_flagged_pages"],

        "Unicode audit differs from Step 08D."
    )

    require(

        stats["raw_lines"]

        == stats["blank_lines"]

        + stats["eligible_lines"]

        + stats["quarantined_lines"]

        + stats["removed_boilerplate_lines"],

        "Line accounting mismatch."
    )

    require(

        stats["eligible_segments"] > 0,

        "No eligible text."
    )

    require(

        len(read_jsonl(quarantine_path))

        == stats["quarantined_lines"],

        "Quarantine count mismatch."
    )

    require(

        len(read_jsonl(removed_path))

        == stats["removed_boilerplate_lines"],

        "Removal count mismatch."
    )

    documents = [

        {

            "document_id": document_id,

            **{

                name: counter[name]

                for name in (

                    "pages",

                    "eligible_pages",

                    "eligible_segments",

                    "quarantined_lines",

                    "removed_boilerplate_lines",

                    "legacy_unicode_flagged_pages",

                    "native_words",

                    "eligible_words"
                )
            }
        }

        for document_id, counter

        in sorted(per_document.items())
    ]

    save_csv(

        output / "document_metrics.csv",

        documents
    )

    save_csv(

        output / "page_metrics.csv",

        page_metrics
    )

    with (

        output / "unicode_character_metrics.csv"

    ).open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "document_id",

            "codepoint",

            "occurrences"
        ])

        for (

            document_id,

            codepoint

        ), count in sorted(glyphs.items()):

            writer.writerow([

                document_id,

                codepoint,

                count
            ])

    summary = {

        "project": "DocuMind AI",

        "step": 10,

        "documents": EXPECTED_DOCS,

        "processed_pages":
            len(final_pages),

        "verified_source_hashes":
            EXPECTED_DOCS,

        **dict(stats),

        "pages_without_eligible_text": (

            EXPECTED_PAGES

            - stats["eligible_pages"]
        ),

        "line_accounting_verified": True,

        "source_line_links_verified": True,

        "ocr_rag_evidence_enabled": False,

        "table_rag_evidence_enabled": False,

        "duplicate_segments_removed": 0,

        "unicode_guessed_repairs": 0,

        "controlled_tests": tests,

        "stage_passed": True,

        "scope": (

            "Conservative native-text normalization, "

            "line quarantine and source provenance. "

            "Not semantic accuracy validation."
        ),

        "processing_seconds": round(

            time.perf_counter() - start_time,

            2
        )
    }

    for record in documents:

        print(

            record["document_id"],

            "| pages:", record["pages"],

            "| segments:", record["eligible_segments"],

            "| quarantined lines:", record["quarantined_lines"]
        )

    create_dashboard(

        output / "preprocessing_dashboard.html",

        summary,

        documents,

        examples
    )

    (

        output / "text_preprocessing_summary.json"

    ).write_text(

        json.dumps(
            summary,
            indent=2
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 60)

    print("STEP 10 TEXT PREPROCESSING SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", output)

    print("STEP 10 EXECUTION FINISHED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--self-test",

        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            run_controlled_tests()

            print("\nALL CONTROLLED TESTS PASSED")

        else:

            main()

    except Exception as error:

        print(

            "STEP 10 STOPPED:", error,

            file=sys.stderr
        )

        sys.exit(1)
