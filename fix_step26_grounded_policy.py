from pathlib import Path

path = Path(
    "scripts/step26_rag_architecture_comparison.py"
)

source = path.read_text(encoding="utf-8-sig")

section_start = source.index(
    '        if name == "retrieval":'
)

section_end = source.index(
    '        summaries[name] = summary',
    section_start
)

section = source[section_start:section_end]

marker = '        else:\n\n            require('

if section.count(marker) != 1:
    raise RuntimeError(
        "Expected evidence-policy block not found"
    )

addition = '''
        elif name == "grounded":

            # Step 24C inherits verified native-text
            # evidence from the previous retrieval pipeline.

            for field in (
                "ocr_retrieval_enabled",
                "table_cell_retrieval_enabled"
            ):

                require(
                    field not in summary
                    or summary[field] is False,
                    f"Unexpected evidence policy: {field}"
                )

            require(
                summary["same_original_contexts_verified"]
                is True,
                "Grounded contexts not verified"
            )

            require(
                summary["source_character_offsets_verified"]
                is True,
                "Grounded character offsets not verified"
            )

            require(
                summary["execution_errors"] == 0,
                "Grounded experiment has errors"
            )

            grounded_rows = read_jsonl(
                path.parent
                / "grounded_generation_results.jsonl"
            )

            require(
                len(grounded_rows)
                == summary["questions"],
                "Grounded question count mismatch"
            )

            verified_count = 0

            for row in grounded_rows:

                for citation in row["resolved_quotes"]:

                    chunk_id = citation["chunk_id"]

                    require(
                        chunk_id in metadata,
                        f"Unknown grounded chunk: {chunk_id}"
                    )

                    chunk = metadata[chunk_id]

                    require(
                        chunk["ocr_evidence_enabled"]
                        is False
                        and chunk[
                            "table_cell_evidence_enabled"
                        ] is False,
                        "Ineligible grounded evidence"
                    )

                    require(
                        chunk["evidence_type"]
                        == "native_text_candidate",
                        "Non-native evidence detected"
                    )

                    require(
                        chunk["document_id"]
                        == citation["document_id"],
                        "Grounded document mismatch"
                    )

                    require(
                        chunk["source_sha256"]
                        == citation["source_sha256"],
                        "Grounded source hash mismatch"
                    )

                    start = citation["start_char"]

                    end = citation[
                        "end_char_exclusive"
                    ]

                    quote = citation["quote"]

                    require(
                        0 <= start < end
                        <= len(chunk["text"]),
                        "Invalid citation offsets"
                    )

                    require(
                        chunk["text"][start:end] == quote,
                        "Grounded quotation mismatch"
                    )

                    verified_count += 1

            require(
                verified_count
                == summary["published_quotes"],
                "Grounded quotation count mismatch"
            )

            print(
                "Step 24C native evidence verified:",
                verified_count,
                "quotations"
            )

        else:

            require('''

section = section.replace(
    marker,
    addition,
    1
)

fixed = (
    source[:section_start]
    + section
    + source[section_end:]
)

compile(fixed, str(path), "exec")

backup = path.with_suffix(
    ".py.grounded_policy.bak"
)

if not backup.exists():
    backup.write_bytes(path.read_bytes())

path.write_text(
    fixed,
    encoding="utf-8"
)

print("=" * 60)
print("STEP 26 GROUNDED EVIDENCE CORRECTION SUCCESSFUL")
print("=" * 60)