import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "document_processing_qa"

QUEUE = OUTPUT / "manual_review_queue.csv"

DECISIONS = {
    "S001": ("PASS", "Main title and identifier match; decorative artwork excluded."),
    "S002": ("FAIL", "DOI transcription error."),
    "S003": ("PASS", "Title, version and date match."),
    "S004": ("FAIL", "XSS transcribed as XSsS."),
    "S005": ("FAIL", "Spelling errors and extra columns."),
    "S006": ("PASS", "Four-column table preserved."),
    "S007": ("PASS", "Risk tier table preserved."),
    "S008": ("FAIL", "Excessive row and column splitting."),
    "S009": ("FAIL", "Duplicate and fragmented cells."),
    "S010": ("FAIL", "Duplicate task descriptions."),
    "S011": ("FAIL", "Four columns extracted as twelve."),
    "S012": ("FAIL", "Invalid character mapping."),
    "S013": ("FAIL", "Duplicate cells and fragmented rows."),
    "S014": ("FAIL", "Incorrect table dimensions."),
    "S015": ("FAIL", "Complex table fragmentation."),
    "S016": ("FAIL", "Extra columns and repeated content."),
    "S017": ("FAIL", "False-positive table detection."),
    "S018": ("FAIL", "Two columns extracted as six."),
    "S019": ("FAIL", "Character errors and extra columns."),
    "S020": ("FAIL", "Complex merged-cell handling errors.")
}

with QUEUE.open("r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    fields = list(reader.fieldnames)

sample_ids = [row["sample_id"] for row in rows]

if (
    len(rows) != 20
    or len(set(sample_ids)) != 20
    or set(sample_ids) != set(DECISIONS)
):
    raise ValueError("Review sample alignment failed.")

for row in rows:
    status, notes = DECISIONS[row["sample_id"]]
    row["status"] = status
    row["notes"] = notes

    row["review_method"] = (
        "AI-assisted visual comparison"
    )

fields.append("review_method")

with (
    OUTPUT / "manual_review_results.csv"
).open("w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

counts = Counter(row["status"] for row in rows)

ocr_rows = [
    row for row in rows
    if row["review_type"] == "OCR"
]

table_rows = [
    row for row in rows
    if row["review_type"] == "TABLE"
]

with (
    OUTPUT / "document_qa_summary.json"
).open("r", encoding="utf-8") as f:
    summary = json.load(f)

if not summary.get("structural_qa_passed"):
    raise ValueError("Structural QA has not passed.")

summary.update({
    "sample_review_completed": True,
    "manual_review_completed": False,
    "review_method": "AI-assisted visual comparison",
    "independent_human_review_completed": False,
    "reviewed_samples": len(rows),
    "passed_samples": counts["PASS"],
    "failed_samples": counts["FAIL"],
    "ocr_reviewed_samples": len(ocr_rows),
    "ocr_passed_samples": sum(
        row["status"] == "PASS"
        for row in ocr_rows
    ),
    "table_reviewed_samples": len(table_rows),
    "table_passed_samples": sum(
        row["status"] == "PASS"
        for row in table_rows
    ),
    "false_positive_table_samples": sum(
        row["sample_id"] == "S017"
        and row["status"] == "FAIL"
        for row in table_rows
    ),
    "table_cell_retrieval_enabled": False,
    "qa_workflow_completed": True,
    "qa_status": "SAMPLE REVIEW COMPLETE - DEFECTS FOUND",
    "downstream_policy": (
        "Preserve original native text. "
        "Keep unverified OCR and table outputs separate. "
        "Do not treat unverified table cells as evidence."
    ),
    "review_limitation": (
        "Selected sample review only. "
        "Not representative corpus-wide accuracy."
    )
})

with (
    OUTPUT / "document_qa_final_summary.json"
).open("w", encoding="utf-8") as f:

    json.dump(summary, f, indent=2)

print("=" * 60)
print("DOCUMIND AI - FINAL DOCUMENT QA")
print("=" * 60)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSTEP 09 QA WORKFLOW FINISHED")
print("Extraction defects recorded.")
print("Original data preserved.")