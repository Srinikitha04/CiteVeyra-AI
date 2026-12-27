import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs" / "dataset_collection"
MANIFEST = ROOT / "data" / "dataset_manifest.csv"

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE = "https://nvlpubs.nist.gov/nistpubs/"


DOCUMENTS = [
    (
        "DOC001",
        "AI Risk Management Framework",
        "Artificial Intelligence",
        "ai/NIST.AI.100-1.pdf",
    ),
    (
        "DOC002",
        "Generative AI Risk Profile",
        "Artificial Intelligence",
        "ai/NIST.AI.600-1.pdf",
    ),
    (
        "DOC003",
        "Cybersecurity Framework Version 1.1",
        "Cybersecurity Framework",
        "cswp/nist.cswp.04162018.pdf",
    ),
    (
        "DOC004",
        "Cybersecurity Framework Version 2.0",
        "Cybersecurity Framework",
        "CSWP/NIST.CSWP.29.pdf",
    ),
    (
        "DOC005",
        "Guide for Conducting Risk Assessments",
        "Risk Management",
        "Legacy/SP/nistspecialpublication800-30r1.pdf",
    ),
    (
        "DOC006",
        "Risk Management Framework",
        "Risk Management",
        "SpecialPublications/NIST.SP.800-37r2.pdf",
    ),
    (
        "DOC007",
        "Managing Information Security Risk",
        "Risk Management",
        "Legacy/SP/nistspecialpublication800-39.pdf",
    ),
    (
        "DOC008",
        "Security and Privacy Controls",
        "Risk Management",
        "SpecialPublications/NIST.SP.800-53r5.pdf",
    ),
    (
        "DOC009",
        "Security and Privacy Control Assessment",
        "Risk Management",
        "SpecialPublications/NIST.SP.800-53Ar5.pdf",
    ),
    (
        "DOC010",
        "Incident Response Recommendations",
        "Technical Guidelines",
        "SpecialPublications/NIST.SP.800-61r3.pdf",
    ),
    (
        "DOC011",
        "Zero Trust Architecture",
        "Technical Guidelines",
        "SpecialPublications/NIST.SP.800-207.pdf",
    ),
    (
        "DOC012",
        "Secure Software Development Framework",
        "Technical Guidelines",
        "SpecialPublications/NIST.SP.800-218.pdf",
    ),
    (
        "DOC013",
        "Engineering Trustworthy Secure Systems",
        "Technical Guidelines",
        "SpecialPublications/NIST.SP.800-160v1r1.pdf",
    ),
    (
        "DOC014",
        "Digital Identity Guidelines",
        "Technical Guidelines",
        "SpecialPublications/NIST.SP.800-63-4.pdf",
    ),
    (
        "DOC015",
        "Enterprise Cybersecurity Risk Management",
        "Risk Management",
        "ir/2025/NIST.IR.8286r1.pdf",
    ),
]


def check_pdf(content):
    if len(content) < 1024:
        raise ValueError("File is too small")

    if not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature")

    if b"%%EOF" not in content[-4096:]:
        raise ValueError("PDF end marker missing")


def sha256_hash(content):
    return hashlib.sha256(content).hexdigest()


def load_previous_manifest():
    if not MANIFEST.exists():
        return {}

    with MANIFEST.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        return {
            row["document_id"]: row
            for row in csv.DictReader(file)
        }


def main():
    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 05 - REAL WORLD DATASET COLLECTION")
    print("=" * 60)

    session = requests.Session()

    retries = Retry(
        total=2,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )

    session.mount(
        "https://",
        HTTPAdapter(max_retries=retries),
    )

    session.headers.update({
        "User-Agent": "DocuMindAI-Portfolio-Research/1.0"
    })

    previous = load_previous_manifest()
    records = []
    failures = []
    seen_hashes = set()

    for index, document in enumerate(DOCUMENTS, 1):
        doc_id, title, category, source_path = document

        url = BASE + source_path
        file_name = f"{doc_id}_{Path(source_path).name}"
        destination = RAW_DIR / file_name

        print(f"\n[{index}/{len(DOCUMENTS)}] {title}")

        temporary = destination.with_suffix(".pdf.part")

        try:
            old_record = previous.get(doc_id, {})
            reused = False

            if destination.exists():
                content = destination.read_bytes()

                if (
                    old_record.get("source_url") == url
                    and old_record.get("sha256")
                    == sha256_hash(content)
                ):
                    check_pdf(content)
                    reused = True

            if not reused:
                response = session.get(
                    url,
                    timeout=(20, 120),
                )

                response.raise_for_status()
                content = response.content
                check_pdf(content)

            digest = sha256_hash(content)

            if digest in seen_hashes:
                raise ValueError("Duplicate PDF detected")

            if not reused:
                temporary.write_bytes(content)
                temporary.replace(destination)

            seen_hashes.add(digest)

            records.append({
                "document_id": doc_id,
                "title": title,
                "category": category,
                "file_name": file_name,
                "relative_path": destination.relative_to(
                    ROOT
                ).as_posix(),
                "source_url": url,
                "source_organization": "NIST",
                "access_type": "Public",
                "rights_note": (
                    "Review copyright-marked exceptions"
                ),
                "file_size_bytes": len(content),
                "sha256": digest,
                "collected_at_utc": (
                    old_record.get("collected_at_utc")
                    if reused
                    else datetime.now(
                        timezone.utc
                    ).isoformat()
                ),
                "status": "verified_signature_and_hash",
            })

            print(
                "SUCCESS:",
                file_name,
                f"({len(content) / 1048576:.2f} MB)",
            )

        except Exception as error:
            failures.append({
                "document_id": doc_id,
                "title": title,
                "source_url": url,
                "error": str(error),
            })

            print("FAILED:", error)

        finally:
            if temporary.exists():
                temporary.unlink()

    session.close()

    fields = [
        "document_id",
        "title",
        "category",
        "file_name",
        "relative_path",
        "source_url",
        "source_organization",
        "access_type",
        "rights_note",
        "file_size_bytes",
        "sha256",
        "collected_at_utc",
        "status",
    ]

    with MANIFEST.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(records)

    category_counts = {}

    for record in records:
        category = record["category"]

        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    total_bytes = sum(
        row["file_size_bytes"] for row in records
    )

    summary = {
        "project": "DocuMind AI",
        "step": 5,
        "dataset": "NIST Enterprise Knowledge Corpus",
        "target_documents": len(DOCUMENTS),
        "collected_documents": len(records),
        "failed_documents": len(failures),
        "unique_document_hashes": len(seen_hashes),
        "total_size_mb": round(
            total_bytes / 1048576, 2
        ),
        "category_counts": category_counts,
        "manifest_created": MANIFEST.exists(),
        "collection_passed": (
            len(records) == len(DOCUMENTS)
            and not failures
        ),
        "validation_scope": (
            "PDF signature, EOF marker and SHA256. "
            "Full PDF parsing is pending."
        ),
        "failures": failures,
    }

    summary_path = (
        OUTPUT_DIR / "dataset_collection_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("STEP 05 DATASET COLLECTION SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nManifest:", MANIFEST)
    print("Summary:", summary_path)

    if summary["collection_passed"]:
        print("\nSTEP 05 EXECUTION FINISHED")
    else:
        print("\nSTEP 05 INCOMPLETE - REVIEW FAILED DOWNLOADS")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
