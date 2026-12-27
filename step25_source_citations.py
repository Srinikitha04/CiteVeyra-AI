
import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
import unicodedata

from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import fitz


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

STEP24 = (
    ROOT / "outputs" / "grounded_generation"
    / "run_20261225_202432_854122"
)

STEP16 = (
    ROOT / "outputs" / "vector_database"
    / "run_20261225_151750_675402"
)

DOCUMENT_MANIFEST = (
    ROOT / "outputs" / "document_validation"
    / "validated_documents.csv"
)

NATIVE_PAGES = (
    ROOT / "data" / "processed" / "pages_native.jsonl"
)

OUTPUT_ROOT = ROOT / "outputs" / "source_citations"

EXPECTED_DOCUMENTS = 15
EXPECTED_CHUNKS = 10442
EXPECTED_PAGES = 2302


# ============================================================
# GENERAL UTILITIES
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=True,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def save_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=True,
                    allow_nan=False
                ) + "\n"
            )


def save_csv(path, rows):
    require(bool(rows), f"No records: {path.name}")

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def sha_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def sha_text(text):
    return hashlib.sha256(
        text.encode(
            "utf-8",
            errors="surrogatepass"
        )
    ).hexdigest()


def project_path(value):
    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def esc(value):
    return html.escape(str(value), quote=True)


def safe_url(value):
    value = str(value or "")

    try:
        parsed = urlsplit(value)
    except ValueError:
        return ""

    if (
        parsed.scheme.lower() in {"http", "https"}
        and parsed.netloc
    ):
        return value

    return ""


def unique_lookup(rows, field):
    result = {}

    for row in rows:
        key = row[field]

        require(
            key not in result,
            f"Duplicate {field}: {key}"
        )

        result[key] = row

    return result


def json_roundtrip(value):
    return json.loads(
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False
        )
    )


# ============================================================
# TEXT AND CITATION VALIDATION
# ============================================================

def normalize_token(value):
    return unicodedata.normalize("NFC", value)


def tokenize(text):
    return [
        normalize_token(token)
        for token in re.findall(r"\S+", text)
    ]


def exact_slice(text, quote, start, end):
    return (
        type(start) is int
        and type(end) is int
        and isinstance(quote, str)
        and 0 <= start < end <= len(text)
        and bool(quote.strip())
        and text[start:end] == quote
    )


def pdf_page_index(page_number, page_count):
    require(
        1 <= page_number <= page_count,
        f"Invalid PDF page: {page_number}"
    )

    return page_number - 1


def pdf_page_url(path, page_number):
    return (
        path.resolve().as_uri()
        + f"#page={page_number}"
    )


def contiguous_matches(tokens, target):
    if not target:
        return []

    if len(target) > len(tokens):
        return []

    size = len(target)

    return [
        i
        for i in range(len(tokens) - size + 1)
        if tokens[i:i + size] == target
    ]


# ============================================================
# EXACT PDF QUOTE LOCATION
# ============================================================

def locate_quote(page, quote):
    target = tokenize(quote)

    if not target:
        return "not_found", []

    matches = {}

    for sort_order in (False, True):

        words = page.get_text(
            "words",
            sort=sort_order
        )

        tokens = [
            normalize_token(str(word[4]))
            for word in words
        ]

        starts = contiguous_matches(
            tokens,
            target
        )

        for start in starts:

            selected = words[
                start:start + len(target)
            ]

            # JSON-safe coordinate lists.
            coordinates = [
                [float(v) for v in word[:4]]
                for word in selected
            ]

            key = tuple(
                tuple(round(v, 3) for v in rect)
                for rect in coordinates
            )

            matches[key] = coordinates

    if not matches:
        return "not_found", []

    if len(matches) > 1:
        return "ambiguous", []

    return (
        "exact_unique",
        next(iter(matches.values()))
    )


# ============================================================
# VERIFY ORIGINAL PDF DOCUMENTS
# ============================================================

def load_documents():

    rows = read_csv(DOCUMENT_MANIFEST)
    documents = {}

    for row in rows:

        document_id = row["document_id"]

        require(
            document_id not in documents,
            f"Duplicate document: {document_id}"
        )

        path = project_path(
            row["validated_path"]
        )

        require(
            path.is_file(),
            f"PDF missing: {path}"
        )

        digest = sha_file(path)

        require(
            digest.lower()
            == row["sha256"].lower(),
            f"PDF hash mismatch: {document_id}"
        )

        expected_pages = int(row["page_count"])

        with fitz.open(str(path)) as doc:

            require(
                doc.is_pdf,
                f"Not a PDF: {path}"
            )

            require(
                doc.page_count == expected_pages,
                f"PDF page count mismatch: {document_id}"
            )

        documents[document_id] = {
            "path": path,
            "sha256": digest,
            "page_count": expected_pages
        }

    require(
        len(documents) == EXPECTED_DOCUMENTS,
        "Unexpected number of documents"
    )

    require(
        sum(
            d["page_count"]
            for d in documents.values()
        ) == EXPECTED_PAGES,
        "Unexpected total PDF pages"
    )

    return documents


# ============================================================
# VERIFY INDEX METADATA
# ============================================================

def load_index_metadata():

    summary_path = (
        STEP16 / "vector_database_summary.json"
    )

    summary = read_json(summary_path)

    require(
        summary.get("stage_passed") is True,
        "Step 16 validation failed"
    )

    manifest_path = project_path(
        summary["index_manifest"]
    )

    require(
        sha_file(manifest_path)
        == summary["index_manifest_sha256"],
        "Index manifest hash mismatch"
    )

    manifest = read_json(manifest_path)

    candidates = [
        item
        for item in manifest["indexes"]
        if item["index_id"]
        == "minilm_fixed_words"
    ]

    require(
        len(candidates) == 1,
        "MiniLM fixed-size index not found"
    )

    entry = candidates[0]

    metadata_path = project_path(
        entry["metadata_path"]
    )

    require(
        sha_file(metadata_path)
        == entry["metadata_sha256"],
        "Metadata hash mismatch"
    )

    rows = read_jsonl(metadata_path)

    require(
        len(rows) == EXPECTED_CHUNKS,
        "Unexpected chunk count"
    )

    for i, row in enumerate(rows):

        require(
            row["embedding_row"] == i,
            "Embedding row alignment mismatch"
        )

        require(
            sha_text(row["text"])
            == row["text_sha256"],
            f"Chunk hash mismatch: {row['chunk_id']}"
        )

    return (
        unique_lookup(rows, "chunk_id"),
        [summary_path, manifest_path, metadata_path]
    )


# ============================================================
# VERIFY NATIVE PAGE PROVENANCE
# ============================================================

def verify_native_page(chunk, page_lookup):

    page_id = chunk["page_id"]

    require(
        page_id in page_lookup,
        f"Native page missing: {page_id}"
    )

    page = page_lookup[page_id]

    for field in (
        "document_id",
        "page_number",
        "source_sha256",
        "source_url"
    ):

        require(
            page[field] == chunk[field],
            f"Native page identity mismatch: {field}"
        )

    require(
        sha_text(page["text"])
        == chunk["native_text_sha256"],
        f"Native page text changed: {page_id}"
    )


# ============================================================
# VERIFY EACH PUBLISHED CITATION
# ============================================================

def verify_citation(
    citation,
    metadata,
    documents,
    native_pages
):

    chunk_id = citation["chunk_id"]

    require(
        chunk_id in metadata,
        f"Unknown chunk: {chunk_id}"
    )

    chunk = metadata[chunk_id]

    document_id = chunk["document_id"]

    require(
        citation["document_id"] == document_id,
        "Citation document mismatch"
    )

    for field in (
        "title",
        "source_url",
        "source_sha256"
    ):

        require(
            citation[field] == chunk[field],
            f"Citation mismatch: {field}"
        )

    page_number = int(chunk["page_number"])

    cited_page = citation.get(
        "pdf_page",
        citation.get("page_number")
    )

    require(
        cited_page is not None,
        "Citation page missing"
    )

    require(
        int(cited_page) == page_number,
        "Incorrect citation page"
    )

    require(
        exact_slice(
            chunk["text"],
            citation["quote"],
            citation["start_char"],
            citation["end_char_exclusive"]
        ),
        "Invalid quotation or character offsets"
    )

    require(
        document_id in documents,
        "Original PDF missing"
    )

    source = documents[document_id]

    require(
        source["sha256"].lower()
        == chunk["source_sha256"].lower(),
        "Original PDF identity mismatch"
    )

    pdf_page_index(
        page_number,
        source["page_count"]
    )

    verify_native_page(
        chunk,
        native_pages
    )

    return chunk, source, page_number


# ============================================================
# RENDER ORIGINAL PDF AND HIGHLIGHT VERIFIED WORDS
# ============================================================

def create_preview(
    pdf_path,
    page_number,
    quote,
    image_path
):

    with fitz.open(str(pdf_path)) as doc:

        index = pdf_page_index(
            page_number,
            doc.page_count
        )

        page = doc.load_page(index)

        status, coordinates = locate_quote(
            page,
            quote
        )

        if status == "exact_unique":

            rectangles = [
                fitz.Rect(*rect)
                for rect in coordinates
            ]

            annotation = page.add_highlight_annot(
                rectangles
            )

            annotation.set_colors(
                stroke=(1, 0.85, 0)
            )

            annotation.set_opacity(0.35)
            annotation.update()

        # Annotations are in memory only.
        # Original PDF is never saved or modified.

        pix = page.get_pixmap(
            matrix=fitz.Matrix(1.5, 1.5),
            alpha=False,
            annots=True
        )

        pix.save(str(image_path))

        image_width = pix.width
        image_height = pix.height

    require(
        image_path.is_file()
        and image_path.stat().st_size > 0,
        "PDF preview rendering failed"
    )

    return {
        "highlight_status": status,
        "highlighted_words": len(coordinates),

        # Permanent JSON readback fix.
        "bounding_boxes": [
            list(rect)
            for rect in coordinates
        ],

        "image_width": image_width,
        "image_height": image_height,
        "preview_sha256": sha_file(image_path)
    }


# ============================================================
# CONTROLLED TESTS
# ============================================================

def controlled_tests():

    checks = {

        "exact_quote_valid":
            exact_slice(
                "Alpha beta gamma",
                "beta",
                6,
                10
            ),

        "fabricated_quote_rejected":
            not exact_slice(
                "Alpha beta gamma",
                "wrong",
                6,
                10
            ),

        "incorrect_offsets_rejected":
            not exact_slice(
                "Alpha beta gamma",
                "beta",
                0,
                4
            ),

        "empty_quote_rejected":
            not exact_slice(
                "abc",
                "",
                0,
                0
            ),

        "negative_offset_rejected":
            not exact_slice(
                "abc",
                "a",
                -1,
                1
            ),

        "first_pdf_page":
            pdf_page_index(1, 5) == 0,

        "last_pdf_page":
            pdf_page_index(5, 5) == 4,

        "contiguous_match":
            contiguous_matches(
                ["alpha", "beta", "gamma"],
                ["beta", "gamma"]
            ) == [1],

        "noncontiguous_rejected":
            contiguous_matches(
                ["alpha", "beta", "gamma"],
                ["alpha", "gamma"]
            ) == [],

        "duplicate_location_detected":
            contiguous_matches(
                ["a", "b", "a", "b"],
                ["a", "b"]
            ) == [0, 2],

        "unicode_canonical_match":
            tokenize("Cafe\u0301")
            == tokenize("Caf\u00e9"),

        "unsafe_url_rejected":
            safe_url("javascript:alert(1)")
            == "",

        "valid_https_url":
            safe_url(
                "https://example.com/file.pdf"
            ) != "",

        "json_coordinate_roundtrip":
            json_roundtrip({
                "bounding_boxes": [
                    [10.0, 20.0, 30.0, 40.0]
                ]
            }) == {
                "bounding_boxes": [
                    [10.0, 20.0, 30.0, 40.0]
                ]
            },

        "empty_coordinates_roundtrip":
            json_roundtrip({
                "bounding_boxes": []
            }) == {
                "bounding_boxes": []
            }
    }

    try:
        pdf_page_index(0, 5)
        checks["invalid_page_rejected"] = False

    except RuntimeError:
        checks["invalid_page_rejected"] = True

    with fitz.open() as doc:

        page = doc.new_page()

        page.insert_text(
            (72, 72),
            "Alpha beta gamma delta"
        )

        status, boxes = locate_quote(
            page,
            "beta gamma"
        )

        checks["real_pdf_exact_location"] = (
            status == "exact_unique"
            and len(boxes) == 2
        )

        checks["real_pdf_coordinates_json_safe"] = (
            json_roundtrip(boxes) == boxes
        )

        status, boxes = locate_quote(
            page,
            "fabricated text"
        )

        checks["unknown_pdf_quote_rejected"] = (
            status == "not_found"
            and not boxes
        )

        page.insert_text(
            (72, 100),
            "Alpha beta gamma delta"
        )

        status, boxes = locate_quote(
            page,
            "beta gamma"
        )

        checks["ambiguous_quote_not_highlighted"] = (
            status == "ambiguous"
            and not boxes
        )

        status, boxes = locate_quote(
            page,
            "gamma delta Alpha"
        )

        checks["cross_line_exact_matching"] = (
            status == "exact_unique"
            and len(boxes) == 3
        )

    print("\nCONTROLLED TESTS")

    for name, passed in checks.items():

        print(
            ("PASS" if passed else "FAIL")
            + " - "
            + name
        )

    require(
        all(checks.values()),
        "Controlled tests failed"
    )

    return checks


# ============================================================
# HTML DASHBOARD GENERATION
# ============================================================

def dashboard(
    out,
    questions,
    citations,
    summary
):

    cards = []

    for question in questions:

        qid = question["question_id"]

        records = [
            c for c in citations
            if c["question_id"] == qid
        ]

        blocks = []

        for c in records:

            status = c["highlight_status"]

            if status == "exact_unique":
                label = "Exact PDF word location verified"
                css = "success"

            elif status == "ambiguous":
                label = (
                    "Multiple locations found. "
                    "Highlight omitted."
                )
                css = "warning"

            else:
                label = (
                    "Exact location unavailable. "
                    "Original PDF page shown."
                )
                css = "warning"

            external_url = safe_url(
                c["source_url"]
            )

            external_link = ""

            if external_url:

                external_link = (
                    f'<a href="{esc(external_url)}" '
                    'target="_blank" '
                    'rel="noopener noreferrer">'
                    'Official source</a>'
                )

            verification = {
                "source_sha256": c["source_sha256"],
                "page_id": c["page_id"],
                "highlight_status":
                    c["highlight_status"],
                "highlighted_words":
                    c["highlighted_words"],
                "bounding_boxes":
                    c["bounding_boxes"]
            }

            blocks.append(f"""
            <div class="evidence">

              <div class="details">

                <span class="pill">
                  {esc(c['citation_id'])}
                </span>

                <h3>{esc(c['title'])}</h3>

                <p class="muted">
                  {esc(c['document_id'])}
                  | PDF page {c['pdf_page']}
                  | {esc(c['chunk_id'])}
                </p>

                <blockquote>
                  {esc(c['quote'])}
                </blockquote>

                <p class="{css}">
                  {esc(label)}
                </p>

                <p class="success">
                  Original PDF hash verified
                </p>

                <p class="success">
                  Exact chunk quotation verified
                </p>

                <p>
                  Character offsets:
                  {c['start_char']} -
                  {c['end_char_exclusive']}
                  (end exclusive)
                </p>

                <div class="links">

                  <a href="{esc(c['local_pdf_link'])}"
                     target="_blank">
                    Open original PDF
                  </a>

                  {external_link}

                </div>

                <details>
                  <summary>Verification details</summary>
                  <pre>{esc(json.dumps(
                      verification,
                      indent=2
                  ))}</pre>
                </details>

              </div>

              <div class="preview">

                <a href="{esc(c['preview_image'])}"
                   target="_blank">

                  <img
                    src="{esc(c['preview_image'])}"
                    loading="lazy"
                    alt="Original PDF page preview">

                </a>

                <p class="muted">
                  Click image to enlarge
                </p>

              </div>

            </div>
            """)

        if not blocks:

            blocks.append("""
            <p class="warning">
              No published evidence citations.
            </p>
            """)

        cards.append(f"""
        <section class="question"
                 data-status="{esc(question['status'])}"
                 data-text="{esc(
                     qid + ' ' + question['question']
                 )}">

          <span class="pill">{esc(qid)}</span>

          <h2>{esc(question['question'])}</h2>

          <p class="muted">
            Status: {esc(question['status'])}
            | Citations: {len(records)}
          </p>

          <details>

            <summary>
              View Step 24C extractive answer
            </summary>

            <div class="answer">
              {esc(question['answer'])}
            </div>

          </details>

          {''.join(blocks)}

        </section>
        """)

    metric_data = [

        (
            "Verified citations",
            summary["verified_citations"]
        ),

        (
            "Cited documents",
            summary["cited_documents"]
        ),

        (
            "Rendered previews",
            summary["rendered_previews"]
        ),

        (
            "Highlighted citations",
            summary["highlighted_citations"]
        ),

        (
            "Page-only previews",
            summary["page_only_citations"]
        ),

        (
            "Citation errors",
            summary["citation_errors"]
        )
    ]

    metrics_html = "".join(

        f'<div class="metric">'
        f'<span class="muted">{esc(label)}</span>'
        f'<strong>{esc(value)}</strong>'
        f'</div>'

        for label, value in metric_data
    )

    page = """
<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
      content="width=device-width,initial-scale=1">

<title>DocuMind AI | Source Citations</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #0b1220;
    color: #e2e8f0;
    font-family: Segoe UI, Arial, sans-serif;
    line-height: 1.6;
}

header {
    padding: 32px;
    background: #111c30;
    border-bottom: 1px solid #27364e;
}

header h1 {
    margin: 0;
    font-size: 30px;
}

main {
    max-width: 1500px;
    margin: auto;
    padding: 25px;
}

.muted {
    color: #94a3b8;
}

.metrics {
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
}

.metric, .question {

    background: #131f32;
    border: 1px solid #2a3a53;
    border-radius: 14px;
    padding: 22px;
}

.metric strong {
    display: block;
    font-size: 32px;
    color: #5eead4;
}

.question {
    margin-bottom: 25px;
}

.evidence {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
    border-top: 1px solid #34445b;
    padding: 24px 0;
    margin-top: 20px;
}

.preview img {
    display: block;
    width: 100%;
    max-height: 850px;
    object-fit: contain;
    background: #fff;
    border-radius: 8px;
}

blockquote {
    margin: 18px 0;
    padding: 16px;
    background: #0b1526;
    border-left: 4px solid #2dd4bf;
    white-space: pre-wrap;
}

.answer {
    white-space: pre-wrap;
    padding: 16px;
}

.pill {
    display: inline-block;
    padding: 4px 12px;
    background: #164e63;
    border-radius: 7px;
    color: #a5f3fc;
}

.success {
    color: #5eead4;
}

.warning {
    color: #fbbf24;
}

a {
    color: #67e8f9;
    text-decoration: none;
}

a:hover {
    text-decoration: underline;
}

.links {
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
}

.filters {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin: 20px 0;
}

input, select {
    padding: 12px;
    border: 1px solid #475569;
    background: #111c30;
    color: #fff;
    border-radius: 8px;
}

input {
    flex: 1;
    min-width: 220px;
}

pre {
    overflow: auto;
    background: #0b1526;
    padding: 14px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

summary {
    cursor: pointer;
    color: #a5f3fc;
}

@media(max-width: 850px) {

    .evidence {
        grid-template-columns: 1fr;
    }
}

</style>

</head>

<body>

<header>

<h1>DocuMind AI | Source Citations</h1>

<p class="muted">
Original PDF evidence, source verification
and page-level traceability.
</p>

<nav class="links">

<a href="citation_records.csv">
Citation records
</a>

<a href="citation_question_metrics.csv">
Question metrics
</a>

<a href="document_citation_metrics.csv">
Document metrics
</a>

<a href="source_citation_summary.json">
Summary
</a>

</nav>

</header>

<main>

<div class="metrics">

__METRICS__

</div>

<p class="warning">
Exact quotations and source identity verification
do not prove semantic answer correctness.
Highlights require a unique contiguous PDF word match.
</p>

<div class="filters">

<input id="search"
       placeholder="Search question or question ID"
       oninput="filterQuestions()">

<select id="status"
        onchange="filterQuestions()">

<option value="all">
All questions
</option>

<option value="answered">
Answered
</option>

<option value="abstain">
Abstained
</option>

</select>

</div>

__CARDS__

<h2>Execution summary</h2>

<pre>__SUMMARY__</pre>

</main>

<script>

function filterQuestions() {

    const search =
        document.getElementById("search")
        .value.toLowerCase();

    const status =
        document.getElementById("status")
        .value;

    document.querySelectorAll(".question")
        .forEach(q => {

            const matchesText =
                q.dataset.text.toLowerCase()
                    .includes(search);

            const matchesStatus =
                status === "all"
                || q.dataset.status === status;

            q.style.display =
                matchesText && matchesStatus
                ? ""
                : "none";
        });
}

</script>

</body>

</html>
"""

    page = page.replace(
        "__METRICS__",
        metrics_html
    )

    page = page.replace(
        "__CARDS__",
        "".join(cards)
    )

    page = page.replace(
        "__SUMMARY__",
        esc(
            json.dumps(
                summary,
                indent=2
            )
        )
    )

    dashboard_path = (
        out / "source_citation_dashboard.html"
    )

    dashboard_path.write_text(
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
    print("STEP 25 - SOURCE CITATIONS AND PDF TRACEABILITY")
    print("=" * 60)

    checks = controlled_tests()

    summary_path = (
        STEP24
        / "grounded_generation_summary.json"
    )

    results_path = (
        STEP24
        / "grounded_generation_results.jsonl"
    )

    previous = read_json(summary_path)

    require(
        previous.get("substep") == "24C"
        and previous.get("stage_passed") is True,
        "Successful Step 24C run required"
    )

    require(
        previous["heldout_questions_used"] == 0,
        "Unexpected held-out usage"
    )

    original_hashes = {

        path: sha_file(path)

        for path in (
            summary_path,
            results_path,
            DOCUMENT_MANIFEST,
            NATIVE_PAGES
        )
    }

    print("\nVerifying original PDF hashes...")

    documents = load_documents()

    print(
        f"Verified original PDFs: {len(documents)}"
    )

    print("\nVerifying index metadata...")

    metadata, metadata_paths = (
        load_index_metadata()
    )

    for path in metadata_paths:

        original_hashes[path] = sha_file(path)

    native_pages = unique_lookup(
        read_jsonl(NATIVE_PAGES),
        "page_id"
    )

    require(
        len(native_pages) == EXPECTED_PAGES,
        "Unexpected native page count"
    )

    rows = read_jsonl(results_path)

    require(
        len(rows) == previous["questions"],
        "Unexpected question count"
    )

    unique_lookup(rows, "question_id")

    run_id = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    out = OUTPUT_ROOT / run_id
    previews = out / "pdf_previews"

    previews.mkdir(
        parents=True,
        exist_ok=False
    )

    citations = []
    questions = []

    cited_documents = set()
    used_pages = set()

    print("\nVerifying and rendering citations...")

    for row in rows:

        qid = row["question_id"]

        grounded = row["grounded_result"]

        answer = grounded["answer"]

        status = answer["status"]

        quote_rows = row["resolved_quotes"]

        require(
            status in {"answered", "abstain"},
            f"Unknown answer status: {qid}"
        )

        if status == "abstain":

            require(
                not quote_rows,
                f"Abstention contains citations: {qid}"
            )

        else:

            require(
                bool(quote_rows),
                f"Answer missing citations: {qid}"
            )

        questions.append({

            "question_id": qid,
            "question": row["question"],
            "status": status,
            "answer": answer["answer"]
        })

        print(
            f"\n{qid} | {status} | "
            f"citations: {len(quote_rows)}"
        )

        for number, citation in enumerate(
            quote_rows,
            start=1
        ):

            chunk, source, page_number = (
                verify_citation(
                    citation,
                    metadata,
                    documents,
                    native_pages
                )
            )

            quote = citation["quote"]

            source_id = citation["source_id"]

            require(
                quote in answer["answer"],
                f"Unpublished quotation: {qid}"
            )

            require(
                f"[{source_id}]" in answer["answer"],
                f"Citation marker missing: {qid}"
            )

            document_id = chunk["document_id"]

            cited_documents.add(document_id)

            used_pages.add(
                (document_id, page_number)
            )

            citation_id = (
                f"{qid}_C{number:03d}"
            )

            image_name = (
                f"{citation_id}_{document_id}"
                f"_P{page_number:04d}.png"
            )

            image_path = previews / image_name

            rendered = create_preview(

                source["path"],
                page_number,
                quote,
                image_path
            )

            record = {

                "citation_id": citation_id,

                "question_id": qid,

                "source_id": source_id,

                "evidence_id": citation.get(
                    "evidence_id",
                    ""
                ),

                "document_id": document_id,

                "title": chunk["title"],

                "page_id": chunk["page_id"],

                "pdf_page": page_number,

                "printed_page_label": chunk.get(
                    "printed_page_label"
                ),

                "chunk_id": chunk["chunk_id"],

                "quote": quote,

                "start_char":
                    citation["start_char"],

                "end_char_exclusive":
                    citation["end_char_exclusive"],

                "source_sha256":
                    source["sha256"],

                "source_url":
                    chunk["source_url"],

                "local_pdf_link":
                    pdf_page_url(
                        source["path"],
                        page_number
                    ),

                "preview_image":
                    f"pdf_previews/{image_name}",

                "exact_chunk_quote_verified": True,

                "native_page_identity_verified": True,

                "pdf_hash_verified": True,

                **rendered
            }

            # Every record must retain the same data
            # after JSON serialization.

            require(
                json_roundtrip(record) == record,
                f"Non-JSON-native citation: {citation_id}"
            )

            citations.append(record)

            print(
                f"  {citation_id} | "
                f"{document_id} | "
                f"PDF page {page_number} | "
                f"{rendered['highlight_status']}"
            )

    require(
        len(citations)
        == previous["published_quotes"],
        "Published citation count mismatch"
    )

    require(
        len(citations)
        == previous["exact_source_quotes"],
        "Exact quotation count mismatch"
    )

    require(
        sum(
            q["status"] == "answered"
            for q in questions
        ) == previous["answered"],
        "Answered question count mismatch"
    )

    require(
        sum(
            q["status"] == "abstain"
            for q in questions
        ) == previous["abstained"],
        "Abstention count mismatch"
    )

    require(
        bool(citations),
        "No verified citations"
    )

    print("\nRechecking original artifacts...")

    for path, digest in original_hashes.items():

        require(
            sha_file(path) == digest,
            f"Original artifact changed: {path}"
        )

    for document_id, source in documents.items():

        require(
            sha_file(source["path"])
            == source["sha256"],
            f"Original PDF changed: {document_id}"
        )

    for record in citations:

        path = out / record["preview_image"]

        require(
            sha_file(path)
            == record["preview_sha256"],
            f"Preview hash mismatch: {path.name}"
        )

    # ========================================================
    # BUILD QUESTION METRICS
    # ========================================================

    question_metrics = []

    for q in questions:

        found = [
            c for c in citations
            if c["question_id"] == q["question_id"]
        ]

        question_metrics.append({

            "question_id": q["question_id"],

            "question": q["question"],

            "status": q["status"],

            "verified_citations": len(found),

            "highlighted_citations": sum(
                c["highlight_status"] == "exact_unique"
                for c in found
            ),

            "unique_documents": len({
                c["document_id"]
                for c in found
            }),

            "unique_pages": len({
                (c["document_id"], c["pdf_page"])
                for c in found
            })
        })

    # ========================================================
    # BUILD DOCUMENT METRICS
    # ========================================================

    document_metrics = []

    for document_id in sorted(documents):

        found = [
            c for c in citations
            if c["document_id"] == document_id
        ]

        source = documents[document_id]

        document_metrics.append({

            "document_id": document_id,

            "pdf_pages": source["page_count"],

            "verified_citations": len(found),

            "unique_cited_pages": len({
                c["pdf_page"]
                for c in found
            }),

            "highlighted_citations": sum(
                c["highlight_status"] == "exact_unique"
                for c in found
            ),

            "source_sha256": source["sha256"],

            "source_hash_verified": True
        })

    # ========================================================
    # SAVE CITATION RECORDS
    # ========================================================

    jsonl_path = (
        out / "citation_records.jsonl"
    )

    save_jsonl(
        jsonl_path,
        citations
    )

    csv_rows = [

        {
            **c,

            "bounding_boxes": json.dumps(
                c["bounding_boxes"]
            )
        }

        for c in citations
    ]

    save_csv(
        out / "citation_records.csv",
        csv_rows
    )

    save_csv(
        out / "citation_question_metrics.csv",
        question_metrics
    )

    save_csv(
        out / "document_citation_metrics.csv",
        document_metrics
    )

    print("\nVerifying JSON citation readback...")

    # Strict readback validation is preserved.
    # Coordinate tuples have been replaced by lists.

    readback = read_jsonl(jsonl_path)

    require(
        readback == citations,
        "Citation readback mismatch"
    )

    print("Citation JSON readback: PASS")

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    locations = Counter(

        c["highlight_status"]

        for c in citations
    )

    highlighted = locations["exact_unique"]

    summary = {

        "project": "DocuMind AI",

        "step": 25,

        "input_step": "24C",

        "input_run": STEP24.name,

        "documents": len(documents),

        "verified_pdf_hashes": len(documents),

        "native_pages": len(native_pages),

        "indexed_chunks": len(metadata),

        "processed_questions": len(questions),

        "answered_questions": previous["answered"],

        "abstained_questions": previous["abstained"],

        "verified_citations": len(citations),

        "expected_citations":
            previous["published_quotes"],

        "citation_exact_match_pct": 100.0,

        "cited_documents": len(cited_documents),

        "unique_cited_pages": len(used_pages),

        "rendered_previews": len(citations),

        "highlighted_citations": highlighted,

        "page_only_citations":
            len(citations) - highlighted,

        "location_not_found":
            locations["not_found"],

        "ambiguous_locations":
            locations["ambiguous"],

        "highlight_coverage_pct": round(
            100 * highlighted / len(citations),
            2
        ),

        "citation_errors": 0,

        "source_character_offsets_verified": True,

        "native_page_identity_verified": True,

        "source_pdf_hashes_verified": True,

        "preview_files_verified": True,

        "citation_json_roundtrip_verified": True,

        "citation_readback_verified": True,

        "original_artifacts_preserved": True,

        "original_pdfs_modified": False,

        "fuzzy_highlights_used": False,

        "new_llm_calls": 0,

        "heldout_questions_used": 0,

        "semantic_accuracy_verified": False,

        "answer_completeness_verified": False,

        "ocr_retrieval_enabled": False,

        "table_cell_retrieval_enabled": False,

        "controlled_tests": checks,

        "stage_passed": True,

        "status":
            "SOURCE_CITATION_IMPLEMENTATION_PASSED",

        "scope": (
            "Exact chunk quotation verification, "
            "native PDF page identity, "
            "source document hashes and page rendering. "
            "Highlighting requires unique contiguous "
            "PDF word matching. "
            "Citation traceability does not establish "
            "semantic answer correctness."
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    dashboard(
        out,
        questions,
        citations,
        summary
    )

    save_json(
        out / "source_citation_summary.json",
        summary
    )

    print("\n" + "=" * 60)
    print("STEP 25 SOURCE CITATION SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", out)
    print("STEP 25 EXECUTION FINISHED")


# ============================================================
# COMMAND LINE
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

            controlled_tests()

            print(
                "\nALL CONTROLLED TESTS PASSED"
            )

        else:

            main()

    except Exception as exc:

        print(
            "\nSTEP 25 STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)
