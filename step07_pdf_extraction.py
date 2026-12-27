import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from documind.pdf_extraction import (
    extract_document,
    SPARSE_WORD_THRESHOLD,
)


VALIDATION_DIR = (
    ROOT / "outputs" / "document_validation"
)

INPUT_FILE = (
    VALIDATION_DIR / "validated_documents.csv"
)

PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = ROOT / "outputs" / "pdf_extraction"

VALIDATED_DIR = PROCESSED_DIR / "validated_pdfs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def write_jsonl(path, records):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )


def write_csv(path, records, fields):

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(records)


def main():

    start_time = time.perf_counter()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 07 - PDF TEXT AND METADATA EXTRACTION")
    print("=" * 60)

    upstream = json.loads(
        (
            VALIDATION_DIR /
            "document_validation_summary.json"
        ).read_text(encoding="utf-8")
    )

    if not upstream["validation_passed"]:
        raise RuntimeError(
            "Step 06 validation must pass first"
        )

    with INPUT_FILE.open(
        encoding="utf-8",
        newline="",
    ) as file:

        documents = list(csv.DictReader(file))

    expected_pages = upstream["total_pages"]

    all_pages = []
    all_metadata = []
    document_metrics = []
    failures = []

    for row in tqdm(
        documents,
        desc="Extracting PDFs",
    ):

        try:
            pdf_path = (
                ROOT / row["validated_path"]
            ).resolve()

            if not pdf_path.is_relative_to(
                VALIDATED_DIR.resolve()
            ):
                raise ValueError("Invalid PDF path")

            metadata, pages = extract_document(
                pdf_path,
                row,
            )

            all_metadata.append(metadata)
            all_pages.extend(pages)

            status_counts = Counter(
                page["text_status"]
                for page in pages
            )

            total_words = sum(
                page["word_count"]
                for page in pages
            )

            total_characters = sum(
                page["character_count"]
                for page in pages
            )

            document_metrics.append({
                "document_id": row["document_id"],
                "title": row["title"],
                "total_pages": len(pages),
                "native_text_pages": status_counts[
                    "native_text"
                ],
                "sparse_pages": status_counts["sparse"],
                "empty_pages": status_counts["empty"],
                "ocr_candidates": sum(
                    page["ocr_candidate"]
                    for page in pages
                ),
                "total_words": total_words,
                "total_characters": total_characters,
            })

            tqdm.write(
                f'{row["document_id"]} | '
                f'{len(pages)} pages | '
                f'{total_words:,} words'
            )

        except Exception as error:

            failures.append({
                "document_id": row["document_id"],
                "error": str(error),
            })

            tqdm.write(
                f'FAILED {row["document_id"]}: {error}'
            )

    write_jsonl(
        PROCESSED_DIR / "pages_native.jsonl",
        all_pages,
    )

    write_jsonl(
        PROCESSED_DIR / "document_metadata.jsonl",
        all_metadata,
    )

    page_fields = [
        "document_id",
        "page_id",
        "page_number",
        "printed_page_label",
        "word_count",
        "character_count",
        "text_status",
        "ocr_candidate",
        "extraction_method",
    ]

    page_metrics = [
        {
            field: page[field]
            for field in page_fields
        }
        for page in all_pages
    ]

    write_csv(
        OUTPUT_DIR / "page_metrics.csv",
        page_metrics,
        page_fields,
    )

    write_csv(
        OUTPUT_DIR / "document_metrics.csv",
        document_metrics,
        [
            "document_id",
            "title",
            "total_pages",
            "native_text_pages",
            "sparse_pages",
            "empty_pages",
            "ocr_candidates",
            "total_words",
            "total_characters",
        ],
    )

    write_csv(
        OUTPUT_DIR / "extraction_failures.csv",
        failures,
        ["document_id", "error"],
    )

    status_counts = Counter(
        page["text_status"]
        for page in all_pages
    )

    unique_page_ids = len({
        page["page_id"]
        for page in all_pages
    })

    unique_document_ids = len({
        record["document_id"]
        for record in all_metadata
    })

    extraction_passed = (
        len(documents) == upstream["accepted_documents"]
        and len(all_metadata) == len(documents)
        and unique_document_ids == len(documents)
        and len(all_pages) == expected_pages
        and unique_page_ids == expected_pages
        and not failures
    )

    summary = {
        "project": "DocuMind AI",
        "step": 7,
        "input_documents": len(documents),
        "processed_documents": len(all_metadata),
        "expected_pages": expected_pages,
        "processed_pages": len(all_pages),
        "unique_page_ids": unique_page_ids,
        "native_text_pages": status_counts[
            "native_text"
        ],
        "sparse_pages": status_counts["sparse"],
        "empty_pages": status_counts["empty"],
        "ocr_candidate_pages": sum(
            page["ocr_candidate"]
            for page in all_pages
        ),
        "total_words": sum(
            page["word_count"]
            for page in all_pages
        ),
        "total_characters": sum(
            page["character_count"]
            for page in all_pages
        ),
        "metadata_records": len(all_metadata),
        "sparse_word_threshold": SPARSE_WORD_THRESHOLD,
        "failed_documents": len(failures),
        "extraction_passed": extraction_passed,
        "processing_seconds": round(
            time.perf_counter() - start_time,
            2,
        ),
        "scope": (
            "Native text extraction and structural "
            "coverage only. OCR, tables, reading order "
            "and semantic accuracy require further QA."
        ),
    }

    (
        OUTPUT_DIR / "pdf_extraction_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("STEP 07 PDF EXTRACTION SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nOutputs saved:", OUTPUT_DIR)

    if extraction_passed:
        print("STEP 07 EXECUTION FINISHED")

    else:
        print("STEP 07 INCOMPLETE - REVIEW REQUIRED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()