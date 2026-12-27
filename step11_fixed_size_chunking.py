
import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
import unicodedata

from collections import (
    Counter,
    defaultdict
)

from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "outputs"
    / "text_preprocessing"
    / "run_20261224_173249_649129"
)

NATIVE = (
    ROOT
    / "data"
    / "processed"
    / "pages_native.jsonl"
)

SIZE = 200
OVERLAP = 40

EXPECTED_PAGES = 2302
EXPECTED_DOCUMENTS = 15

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


def unique(records, field):

    result = {}

    for record in records:

        key = record[field]

        require(
            key not in result,
            f"Duplicate {field}: {key}"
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

    return re.sub(

        r"[ \t\u00a0]+",

        " ",

        unicodedata.normalize(
            "NFC",
            line
        )

    ).strip(" ")


def suspicious(line):

    return any(

        character == "\ufffd"

        or unicodedata.category(
            character
        ) in {"Co", "Cs"}

        or (

            unicodedata.category(character) == "Cc"

            and character != "\t"
        )

        or character in BIDI

        for character in line
    )


def windows(
    number_of_words,
    size=SIZE,
    overlap=OVERLAP
):

    require(

        0 <= overlap < size,

        "Invalid chunk overlap."
    )

    start = 0

    while start < number_of_words:

        end = min(

            start + size,

            number_of_words
        )

        yield start, end

        if end == number_of_words:

            break

        start = end - overlap


def safe_runs(
    segments,
    original_lines
):

    runs = []

    for segment in segments:

        if runs:

            previous = runs[-1][-1]

            require(

                previous["end_line"]

                < segment["start_line"],

                "Overlapping source segments."
            )

            gap = original_lines[

                previous["end_line"]:

                segment["start_line"] - 1
            ]

            # Only verified blank lines can be crossed.
            # Quarantined and removed lines are barriers.

            if all(

                not normalize(line)

                and not suspicious(line)

                for line in gap
            ):

                runs[-1].append(
                    segment
                )

                continue

        runs.append(
            [segment]
        )

    return runs


def word_records(run):

    result = []

    for segment in run:

        position = 0

        for line_number, line in enumerate(

            segment["text"].split("\n"),

            segment["start_line"]
        ):

            for word in line.split():

                result.append((

                    word,

                    segment["segment_id"],

                    position,

                    line_number
                ))

                position += 1

    return result


def source_spans(records):

    spans = []

    for _, segment_id, offset, line in records:

        if (

            spans

            and spans[-1]["segment_id"] == segment_id
        ):

            require(

                spans[-1]["end_word_exclusive"]

                == offset,

                "Noncontiguous source span."
            )

            spans[-1]["end_word_exclusive"] = offset + 1

            spans[-1]["end_line"] = line

        else:

            spans.append({

                "segment_id": segment_id,

                "start_word": offset,

                "end_word_exclusive": offset + 1,

                "start_line": line,

                "end_line": line
            })

    return spans


def run_controlled_tests():

    s1 = {

        "segment_id": "A",

        "start_line": 1,

        "end_line": 1,

        "text": "one two three"
    }

    s2 = {

        "segment_id": "B",

        "start_line": 3,

        "end_line": 3,

        "text": "four five"
    }

    s3 = {

        "segment_id": "C",

        "start_line": 5,

        "end_line": 5,

        "text": "six seven"
    }

    runs = safe_runs(

        [s1, s2, s3],

        [

            "one two three",

            "",

            "four five",

            "bad\ue000",

            "six seven"
        ]
    )

    words = word_records(runs[0])

    spans = source_spans(words[1:4])

    tests = {

        "empty_input": (

            list(windows(0)) == []
        ),

        "short_input": (

            list(windows(90))

            == [(0, 90)]
        ),

        "exact_size": (

            list(windows(200))

            == [(0, 200)]
        ),

        "overlap": (

            list(windows(360))

            == [
                (0, 200),
                (160, 360)
            ]
        ),

        "no_overlap_only_tail": (

            list(windows(201))

            == [
                (0, 200),
                (160, 201)
            ]
        ),

        "complete_coverage": (

            {

                index

                for start, end in windows(1001)

                for index in range(start, end)

            } == set(range(1001))
        ),

        "blank_gap_allowed": (

            len(runs[0]) == 2
        ),

        "quarantine_gap_blocked": (

            len(runs) == 2

            and runs[1][0]["segment_id"] == "C"
        ),

        "exact_word_order": (

            [
                record[0]
                for record in words
            ]

            == [
                "one",
                "two",
                "three",
                "four",
                "five"
            ]
        ),

        "segment_word_offsets": (

            spans == [

                {

                    "segment_id": "A",

                    "start_word": 1,

                    "end_word_exclusive": 3,

                    "start_line": 1,

                    "end_line": 1
                },

                {

                    "segment_id": "B",

                    "start_word": 0,

                    "end_word_exclusive": 1,

                    "start_line": 3,

                    "end_line": 3
                }
            ]
        ),

        "control_character_detection": (

            suspicious("bad\ue000")
        ),

        "normal_symbols_preserved": (

            not suspicious("SI-4(1) √ 5%")
        )
    }

    print("\nCONTROLLED TESTS")

    for name, passed in tests.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status} - {name}")

    require(

        all(tests.values()),

        "Chunking controlled tests failed."
    )

    return tests


def validate_inputs():

    summary = read_json(

        INPUT / "text_preprocessing_summary.json"
    )

    require(

        summary.get("stage_passed") is True

        and summary.get(
            "line_accounting_verified"
        ) is True

        and summary.get(
            "source_line_links_verified"
        ) is True,

        "Step 10 validation gate failed."
    )

    require(

        summary.get(
            "ocr_rag_evidence_enabled"
        ) is False

        and summary.get(
            "table_rag_evidence_enabled"
        ) is False,

        "Unexpected evidence policy."
    )

    native = unique(

        read_jsonl(NATIVE),

        "page_id"
    )

    pages = unique(

        read_jsonl(

            INPUT / "pages_preprocessed.jsonl"
        ),

        "page_id"
    )

    segments = unique(

        read_jsonl(

            INPUT / "preprocessing_segments.jsonl"
        ),

        "segment_id"
    )

    require(

        len(pages) == EXPECTED_PAGES

        and pages.keys() == native.keys(),

        "Page coverage mismatch."
    )

    require(

        len({

            record["document_id"]

            for record in pages.values()

        }) == EXPECTED_DOCUMENTS,

        "Document count mismatch."
    )

    require(

        len(segments)

        == summary["eligible_segments"],

        "Segment count mismatch."
    )

    linked = []

    for page_id, page in pages.items():

        original = native[page_id]

        require(

            page["native_text_sha256"]

            == sha_text(original["text"]),

            f"Native text mismatch: {page_id}"
        )

        for field in (

            "document_id",

            "page_number",

            "source_url",

            "source_sha256"
        ):

            require(

                page[field] == original[field],

                f"Metadata mismatch: {page_id} {field}"
            )

        require(

            page["ocr_rag_evidence_enabled"] is False

            and page["table_rag_evidence_enabled"] is False,

            f"Evidence policy mismatch: {page_id}"
        )

        segment_ids = page["segment_ids"]

        require(

            page["segment_count"] == len(segment_ids),

            "Segment count mismatch."
        )

        linked.extend(segment_ids)

        raw_lines = lines_of(original["text"])

        previous_end = 0

        for segment_id in segment_ids:

            segment = segments[segment_id]

            require(

                all(

                    segment.get(field)

                    == page.get(field)

                    for field in (

                        "page_id",

                        "document_id",

                        "page_number",

                        "source_sha256",

                        "source_url",

                        "native_text_sha256"
                    )
                ),

                f"Segment provenance mismatch: {segment_id}"
            )

            require(

                segment["evidence_type"]

                == "native_text_candidate"

                and segment["ocr_evidence_enabled"] is False

                and segment[
                    "table_cell_evidence_enabled"
                ] is False,

                f"Unexpected evidence type: {segment_id}"
            )

            start = segment["start_line"]

            end = segment["end_line"]

            require(

                previous_end < start <= end <= len(raw_lines),

                f"Invalid source lines: {segment_id}"
            )

            require(

                segment["text"]

                == "\n".join(

                    normalize(line)

                    for line in raw_lines[start - 1:end]
                )

                and bool(segment["text"].split())

                and not suspicious(

                    segment["text"].replace("\n", "")
                ),

                f"Segment content mismatch: {segment_id}"
            )

            previous_end = end

        require(

            page["text"]

            == "\n\n".join(

                segments[segment_id]["text"]

                for segment_id in segment_ids
            ),

            "Page text mismatch."
        )

    require(

        len(linked)

        == len(set(linked))

        == len(segments)

        and set(linked) == set(segments),

        "Unlinked or duplicated segments."
    )

    require(

        sum(

            len(segment["text"].split())

            for segment in segments.values()

        ) == summary["eligible_words"],

        "Eligible word count mismatch."
    )

    return (
        native,
        pages,
        segments,
        summary
    )


def save_csv(path, rows):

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

    examples,

    bins
):

    def escape(value):

        return html.escape(
            str(value),
            quote=True
        )

    values = [

        (
            "Documents",
            summary["documents"]
        ),

        (
            "Eligible pages",
            summary["eligible_pages"]
        ),

        (
            "Chunks",
            summary["chunks"]
        ),

        (
            "Target words",
            SIZE
        ),

        (
            "Overlap words",
            OVERLAP
        ),

        (
            "Word coverage",
            str(summary["word_coverage_pct"]) + "%"
        )
    ]

    cards = "".join(

        f"""
        <div class="card">
            {escape(label)}
            <strong>{escape(value)}</strong>
        </div>
        """

        for label, value in values
    )

    headers = "".join(

        f"<th>{escape(key.replace('_',' ').title())}</th>"

        for key in documents[0]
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

    maximum = max(

        bins.values(),

        default=1

    ) or 1

    bars = ""

    for label, count in bins.items():

        bars += f"""

        <div class="barrow">

            <span>{escape(label)}</span>

            <div class="track">

                <div
                    class="bar"
                    style="width:{100 * count / maximum:.2f}%"
                ></div>

            </div>

            <b>{count}</b>

        </div>
        """

    samples = ""

    for chunk in examples:

        samples += f"""

        <section>

            <h2>{escape(chunk["chunk_id"])}</h2>

            <p>

                {escape(chunk["title"])}
                |
                PDF page {chunk["page_number"]}
                |
                {chunk["word_count"]} words

            </p>

            <pre>{escape(chunk["text"])}</pre>

            <p>

                Source lines:
                {chunk["start_line"]}
                –
                {chunk["end_line"]}

            </p>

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

    <title>DocuMind AI | Fixed-size Chunking</title>

    <style>

    body {{

        background:#131922;

        color:#e3edf4;

        font:15px Arial,sans-serif;

        max-width:1400px;

        margin:auto;

        padding:28px;

    }}

    h1,h2 {{

        color:#5cc8ea;

    }}

    .grid {{

        display:grid;

        grid-template-columns:
            repeat(auto-fit,minmax(155px,1fr));

        gap:12px;

    }}

    .card,section {{

        background:#202b3b;

        padding:16px;

        border-radius:12px;

        margin-bottom:14px;

    }}

    strong {{

        display:block;

        font-size:26px;

        margin-top:8px;

    }}

    table {{

        width:100%;

        border-collapse:collapse;

    }}

    td,th {{

        text-align:left;

        padding:9px;

        border-bottom:1px solid #3d5060;

    }}

    pre {{

        white-space:pre-wrap;

        overflow-wrap:anywhere;

    }}

    .barrow {{

        display:grid;

        grid-template-columns:100px 1fr 65px;

        gap:10px;

        margin:10px 0;

        align-items:center;

    }}

    .track {{

        height:16px;

        background:#303b4b;

        border-radius:6px;

    }}

    .bar {{

        height:100%;

        background:#5cc8ea;

        border-radius:6px;

    }}

    </style>

    </head>

    <body>

    <h1>DOCUMIND AI | Fixed-size Chunking</h1>

    <p>

        Word-based baseline. Chunks respect
        PDF page and excluded-line boundaries.
        Coverage refers to eligible native words,
        not all original text or semantic accuracy.

    </p>

    <div class="grid">

        {cards}

    </div>

    <h2>Chunk length distribution (words)</h2>

    {bars}

    <h2>Document-level metrics</h2>

    <table>

        <thead>

            <tr>{headers}</tr>

        </thead>

        <tbody>

            {rows}

        </tbody>

    </table>

    <h2>Chunk examples and source references</h2>

    {samples}

    </body>

    </html>
    """

    path.write_text(

        dashboard,

        encoding="utf-8"
    )


def main():

    started = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 11 - FIXED-SIZE CHUNKING")
    print("=" * 60)

    tests = run_controlled_tests()

    print("\nValidating Step 10 outputs...")

    (
        native,
        pages,
        segments,
        upstream
    ) = validate_inputs()

    output = (

        ROOT

        / "outputs"

        / "fixed_size_chunking"

        / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True
    )

    chunks_path = (

        output / "chunks_fixed.jsonl"
    )

    per_document = defaultdict(Counter)

    bins = {

        "1-50": 0,

        "51-100": 0,

        "101-150": 0,

        "151-199": 0,

        "200": 0
    }

    hashes = {}

    examples = []

    example_documents = set()

    run_specs = {}

    print("\nCreating fixed-size word chunks...")

    with chunks_path.open(

        "w",

        encoding="utf-8"

    ) as file:

        ordered_pages = sorted(

            pages.items(),

            key=lambda pair: (

                pair[1]["document_id"],

                int(pair[1]["page_number"])
            )
        )

        for page_id, page in ordered_pages:

            document_id = page["document_id"]

            counter = per_document[document_id]

            counter["pages"] += 1

            counter["eligible_pages"] += bool(

                page["segment_ids"]
            )

            raw = lines_of(

                native[page_id]["text"]
            )

            runs = safe_runs(

                [

                    segments[segment_id]

                    for segment_id in page["segment_ids"]
                ],

                raw
            )

            number = 0

            for run_number, run in enumerate(

                runs,

                start=1
            ):

                words = word_records(run)

                run_id = (

                    f"{page_id}_R{run_number:03}"
                )

                run_specs[run_id] = (

                    page_id,

                    [
                        segment["segment_id"]
                        for segment in run
                    ],

                    len(words)
                )

                counter["native_runs"] += 1

                counter["eligible_words"] += len(words)

                for start, end in windows(len(words)):

                    number += 1

                    chunk_id = (

                        f"{page_id}_F{number:04}"
                    )

                    records = words[start:end]

                    text = " ".join(

                        word[0]

                        for word in records
                    )

                    digest = sha_text(text)

                    duplicate_of = hashes.get(digest)

                    hashes.setdefault(

                        digest,

                        chunk_id
                    )

                    spans = source_spans(records)

                    chunk = {

                        field: page.get(field)

                        for field in (

                            "document_id",

                            "page_id",

                            "page_number",

                            "printed_page_label",

                            "title",

                            "source_url",

                            "source_sha256",

                            "native_text_sha256"
                        )
                    }

                    chunk.update({

                        "chunk_id": chunk_id,

                        "run_id": run_id,

                        "strategy": "fixed_words",

                        "target_words": SIZE,

                        "overlap_words": OVERLAP,

                        "run_word_start": start,

                        "run_word_end_exclusive": end,

                        "word_count": end - start,

                        "text": text,

                        "start_line":
                            spans[0]["start_line"],

                        "end_line":
                            spans[-1]["end_line"],

                        "source_spans":
                            spans,

                        "duplicate_of":
                            duplicate_of,

                        "evidence_type":
                            "native_text_candidate",

                        "ocr_evidence_enabled":
                            False,

                        "table_cell_evidence_enabled":
                            False
                    })

                    write_record(file, chunk)

                    counter["chunks"] += 1

                    counter[
                        "chunk_word_occurrences"
                    ] += end - start

                    counter["duplicate_chunks"] += (

                        duplicate_of is not None
                    )

                    word_count = end - start

                    for label in bins:

                        if label == "200":

                            hit = word_count == 200

                        else:

                            lower, upper = map(

                                int,

                                label.split("-")
                            )

                            hit = (

                                lower
                                <= word_count
                                <= upper
                            )

                        if hit:

                            bins[label] += 1

                            break

                    if (

                        document_id not in example_documents

                        and len(examples) < 15
                    ):

                        examples.append(chunk)

                        example_documents.add(document_id)

    print("\nVerifying written chunks and source references...")

    chunks = unique(

        read_jsonl(chunks_path),

        "chunk_id"
    )

    coverage = {

        segment_id: bytearray(

            len(segment["text"].split())
        )

        for segment_id, segment in segments.items()
    }

    observed = defaultdict(list)

    lengths = []

    for chunk_id, chunk in chunks.items():

        page_id, segment_ids, number_of_words = (

            run_specs[chunk["run_id"]]
        )

        require(

            page_id == chunk["page_id"],

            f"Page boundary error: {chunk_id}"
        )

        page = pages[page_id]

        require(

            all(

                chunk[field] == page[field]

                for field in (

                    "document_id",

                    "page_number",

                    "source_url",

                    "source_sha256",

                    "native_text_sha256"
                )
            ),

            f"Metadata mismatch: {chunk_id}"
        )

        require(

            chunk["ocr_evidence_enabled"] is False

            and chunk[
                "table_cell_evidence_enabled"
            ] is False,

            "Evidence gate failed."
        )

        words = word_records(

            [

                segments[segment_id]

                for segment_id in segment_ids
            ]
        )

        start = chunk["run_word_start"]

        end = chunk["run_word_end_exclusive"]

        require(

            0 <= start < end <= len(words)

            and end - start <= SIZE,

            "Invalid chunk interval."
        )

        require(

            chunk["text"]

            == " ".join(

                word[0]

                for word in words[start:end]
            ),

            "Chunk content mismatch."
        )

        require(

            chunk["source_spans"]

            == source_spans(words[start:end]),

            "Source span mismatch."
        )

        require(

            chunk["word_count"] == end - start

            and not suspicious(chunk["text"]),

            "Chunk text quality error."
        )

        for span in chunk["source_spans"]:

            segment_id = span["segment_id"]

            lower = span["start_word"]

            upper = span["end_word_exclusive"]

            coverage[segment_id][lower:upper] = (

                b"\x01" * (upper - lower)
            )

        observed[chunk["run_id"]].append(

            (start, end)
        )

        lengths.append(end - start)

    require(

        set(observed) == set(run_specs),

        "Missing native text run."
    )

    for run_id, (_, _, number_of_words) in run_specs.items():

        require(

            sorted(observed[run_id])

            == list(windows(number_of_words)),

            f"Incorrect overlap or coverage: {run_id}"
        )

    eligible_words = sum(

        len(value)

        for value in coverage.values()
    )

    covered_words = sum(

        sum(value)

        for value in coverage.values()
    )

    require(

        eligible_words

        == upstream["eligible_words"]

        == covered_words,

        "Eligible word coverage incomplete."
    )

    require(

        bool(lengths),

        "No chunks created."
    )

    expected_overlap = sum(

        max(

            0,

            len(list(windows(number_of_words))) - 1

        ) * OVERLAP

        for _, _, number_of_words in run_specs.values()
    )

    require(

        sum(lengths) - eligible_words

        == expected_overlap,

        "Unexpected overlap word occurrences."
    )

    documents = [

        {

            "document_id": document_id,

            **{

                name: counter[name]

                for name in (

                    "pages",

                    "eligible_pages",

                    "native_runs",

                    "eligible_words",

                    "chunks",

                    "chunk_word_occurrences",

                    "duplicate_chunks"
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

        output / "chunk_length_distribution.csv",

        [

            {

                "word_range": label,

                "chunks": count
            }

            for label, count in bins.items()
        ]
    )

    summary = {

        "project": "DocuMind AI",

        "step": 11,

        "documents": len(documents),

        "processed_pages": len(pages),

        "eligible_pages": sum(

            document["eligible_pages"]

            for document in documents
        ),

        "input_segments": len(segments),

        "native_runs": len(run_specs),

        "strategy": "fixed_words",

        "target_words": SIZE,

        "overlap_words": OVERLAP,

        "chunks": len(chunks),

        "min_words": min(lengths),

        "max_words": max(lengths),

        "mean_words": round(

            sum(lengths) / len(lengths),

            2
        ),

        "eligible_words":
            eligible_words,

        "covered_words":
            covered_words,

        "word_coverage_pct": round(

            100 * covered_words / eligible_words,

            2
        ),

        "chunk_word_occurrences":
            sum(lengths),

        "overlap_word_occurrences":
            expected_overlap,

        "duplicate_chunks": sum(

            document["duplicate_chunks"]

            for document in documents
        ),

        "duplicate_chunks_removed": 0,

        "source_spans_verified": True,

        "page_and_gap_boundaries_verified": True,

        "overlap_verified": True,

        "ocr_retrieval_enabled": False,

        "table_cell_retrieval_enabled": False,

        "controlled_tests": tests,

        "stage_passed": True,

        "scope": (

            "Word-based baseline. Eligible native text "

            "coverage only, not retrieval accuracy."
        ),

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    create_dashboard(

        output / "fixed_chunking_dashboard.html",

        summary,

        documents,

        examples,

        bins
    )

    (

        output / "fixed_chunking_summary.json"

    ).write_text(

        json.dumps(
            summary,
            indent=2
        ),

        encoding="utf-8"
    )

    for document in documents:

        print(

            document["document_id"],

            "| chunks:", document["chunks"],

            "| eligible words:", document["eligible_words"]
        )

    print("\n" + "=" * 60)

    print("STEP 11 FIXED-SIZE CHUNKING SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", output)

    print("STEP 11 EXECUTION FINISHED")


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

            "STEP 11 STOPPED:", error,

            file=sys.stderr
        )

        sys.exit(1)
