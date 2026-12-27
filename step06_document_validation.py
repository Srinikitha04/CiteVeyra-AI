import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from documind.ingestion import (
    MAX_FILE_SIZE,
    ValidationError,
    validate_pdf,
    stage_pdf,
)


RAW_DIR = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "dataset_manifest.csv"

VALIDATED_DIR = (
    ROOT / "data" / "processed" / "validated_pdfs"
)

OUTPUT_DIR = ROOT / "outputs" / "document_validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VALIDATED_DIR.mkdir(parents=True, exist_ok=True)


def run_validation_tests():
    results = []

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Validation test document")
        valid_pdf = document.tobytes()

        encrypted_pdf = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="test-owner",
            user_pw="test-password",
        )

    def test(name, function, should_accept):
        try:
            function()
            accepted = True
            detail = "accepted"

        except ValidationError as error:
            accepted = False
            detail = str(error)

        except Exception as error:
            results.append({
                "test": name,
                "passed": False,
                "detail": f"Unexpected error: {error}",
            })
            return

        results.append({
            "test": name,
            "passed": accepted == should_accept,
            "detail": detail,
        })

    test(
        "valid_pdf",
        lambda: validate_pdf("valid.pdf", valid_pdf),
        True,
    )

    test(
        "unsupported_extension",
        lambda: validate_pdf("test.txt", valid_pdf),
        False,
    )

    test(
        "empty_file",
        lambda: validate_pdf("empty.pdf", b""),
        False,
    )

    test(
        "invalid_signature",
        lambda: validate_pdf("fake.pdf", b"Not a PDF"),
        False,
    )

    test(
        "truncated_pdf",
        lambda: validate_pdf(
            "truncated.pdf",
            valid_pdf[:100],
        ),
        False,
    )

    test(
        "oversized_file",
        lambda: validate_pdf(
            "large.pdf",
            valid_pdf,
            max_size=10,
        ),
        False,
    )

    test(
        "password_protected_pdf",
        lambda: validate_pdf(
            "encrypted.pdf",
            encrypted_pdf,
        ),
        False,
    )

    with tempfile.TemporaryDirectory() as temp:
        seen = set()

        stage_pdf(
            "original.pdf",
            valid_pdf,
            temp,
            seen,
        )

        test(
            "duplicate_document",
            lambda: stage_pdf(
                "duplicate.pdf",
                valid_pdf,
                temp,
                seen,
            ),
            False,
        )

        test(
            "source_hash_mismatch",
            lambda: stage_pdf(
                "test.pdf",
                valid_pdf,
                temp,
                set(),
                expected_hash="incorrect_hash",
            ),
            False,
        )

    return results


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
    print("STEP 06 - DOCUMENT UPLOAD AND VALIDATION")
    print("=" * 60)

    with MANIFEST.open(
        encoding="utf-8",
        newline="",
    ) as file:

        documents = list(csv.DictReader(file))

    records = []
    rejected = []
    seen_hashes = set()

    for index, row in enumerate(documents, 1):
        doc_id = row["document_id"]

        print(
            f"\n[{index}/{len(documents)}]",
            row["title"],
        )

        try:
            source = (
                ROOT / row["relative_path"]
            ).resolve()

            if not source.is_relative_to(
                RAW_DIR.resolve()
            ):
                raise ValidationError("invalid_source_path")

            if source.stat().st_size > MAX_FILE_SIZE:
                raise ValidationError("file_size_exceeded")

            content = source.read_bytes()

            result = stage_pdf(
                source.name,
                content,
                VALIDATED_DIR,
                seen_hashes,
                expected_hash=row["sha256"],
            )

            result["document_id"] = doc_id
            result["title"] = row["title"]
            result["category"] = row["category"]
            result["source_url"] = row["source_url"]

            result["validated_path"] = Path(
                result["validated_path"]
            ).relative_to(ROOT).as_posix()

            records.append(result)

            print(
                "ACCEPTED:",
                result["file_name"],
            )

            print("Pages:", result["page_count"])

        except Exception as error:
            rejected.append({
                "document_id": doc_id,
                "reason": str(error),
            })

            print("REJECTED:", error)

    tests = run_validation_tests()

    print("\nAUTOMATED VALIDATION TESTS")

    for test in tests:
        status = "PASS" if test["passed"] else "FAIL"
        print(status, "-", test["test"])

    passed_tests = sum(
        result["passed"] for result in tests
    )

    total_pages = sum(
        row["page_count"] for row in records
    )

    write_csv(
        OUTPUT_DIR / "validated_documents.csv",
        records,
        [
            "document_id",
            "title",
            "category",
            "source_url",
            "file_name",
            "file_size_bytes",
            "page_count",
            "sha256",
            "validation_status",
            "validated_path",
        ],
    )

    write_csv(
        OUTPUT_DIR / "rejected_documents.csv",
        rejected,
        ["document_id", "reason"],
    )

    write_csv(
        OUTPUT_DIR / "validation_test_results.csv",
        tests,
        ["test", "passed", "detail"],
    )

    validation_passed = (
        len(documents) == 15
        and len(records) == 15
        and len(seen_hashes) == 15
        and not rejected
        and passed_tests == len(tests)
    )

    summary = {
        "project": "DocuMind AI",
        "step": 6,
        "input_documents": len(documents),
        "accepted_documents": len(records),
        "rejected_documents": len(rejected),
        "unique_documents": len(seen_hashes),
        "total_pages": total_pages,
        "max_file_size_mb": 50,
        "automated_tests": len(tests),
        "passed_tests": passed_tests,
        "failed_tests": len(tests) - passed_tests,
        "validation_passed": validation_passed,
        "processing_seconds": round(
            time.perf_counter() - start_time,
            2,
        ),
        "scope": (
            "PDF parsing, page loading, source integrity "
            "and controlled validation tests. "
            "Text extraction quality is pending."
        ),
        "rejected": rejected,
    }

    (
        OUTPUT_DIR / "document_validation_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("STEP 06 DOCUMENT VALIDATION SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nOutputs saved:", OUTPUT_DIR)

    if validation_passed:
        print("STEP 06 EXECUTION FINISHED")

    else:
        print("STEP 06 INCOMPLETE - REVIEW REQUIRED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
