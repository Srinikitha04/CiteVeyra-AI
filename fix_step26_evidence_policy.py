from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

path = (
    ROOT / "scripts"
    / "step26_rag_architecture_comparison.py"
)

source = path.read_text(encoding="utf-8-sig")

start = source.index(
    '        require(\n'
    '            summary.get("ocr_retrieval_enabled")'
)

end = source.index(
    '        summaries[name] = summary',
    start
)

replacement = '''
        if name == "retrieval":

            # Step 23 does not store these two policy
            # fields explicitly. Reject explicit conflicts
            # and audit the indexed retrieval evidence.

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
                summary["llm_generation_calls"] == 0,
                "Unexpected Step 23 generation calls"
            )

            require(
                summary["reference_span_relevance_only"]
                is True,
                "Unexpected retrieval evaluation policy"
            )

            index_summary_path = (
                OUTPUTS / "vector_database"
                / "run_20261225_151750_675402"
                / "vector_database_summary.json"
            )

            index_summary = read_json(
                index_summary_path
            )

            manifest_path = Path(
                index_summary["index_manifest"]
            )

            if not manifest_path.is_absolute():
                manifest_path = ROOT / manifest_path

            require(
                sha_file(manifest_path)
                == index_summary["index_manifest_sha256"],
                "Index manifest hash mismatch"
            )

            manifest = read_json(manifest_path)

            entries = [
                item
                for item in manifest["indexes"]
                if item["index_id"]
                == "minilm_fixed_words"
            ]

            require(
                len(entries) == 1,
                "Expected one fixed-size MiniLM index"
            )

            entry = entries[0]

            metadata_path = Path(
                entry["metadata_path"]
            )

            if not metadata_path.is_absolute():
                metadata_path = ROOT / metadata_path

            require(
                sha_file(metadata_path)
                == entry["metadata_sha256"],
                "Index metadata hash mismatch"
            )

            metadata = unique_lookup(
                read_jsonl(metadata_path),
                "chunk_id"
            )

            require(
                len(metadata) == EXPECTED_CHUNKS,
                "Unexpected indexed chunk count"
            )

            for item in metadata.values():

                require(
                    item["ocr_evidence_enabled"] is False
                    and item["table_cell_evidence_enabled"]
                    is False,
                    "Ineligible indexed evidence"
                )

                require(
                    item["evidence_type"]
                    == "native_text_candidate",
                    "Unexpected indexed evidence type"
                )

            rankings_path = (
                path.parent / "retrieval_rankings.csv"
            )

            with rankings_path.open(
                encoding="utf-8-sig",
                newline=""
            ) as f:

                reader = csv.DictReader(f)

                rankings = list(reader)

                columns = reader.fieldnames or []

            require(
                len(rankings)
                == summary["retrieval_result_rows"],
                "Retrieval ranking row count mismatch"
            )

            possible_columns = (
                "chunk_id",
                "retrieved_chunk_id",
                "candidate_chunk_id"
            )

            matched_columns = [
                column
                for column in possible_columns
                if column in columns
            ]

            require(
                bool(matched_columns),
                "Chunk ID missing from retrieval rankings: "
                + str(columns)
            )

            chunk_column = matched_columns[0]

            for record in rankings:

                require(
                    record[chunk_column] in metadata,
                    "Unknown retrieved chunk ID"
                )

            print(
                "Step 23 native evidence policy verified"
            )

        else:

            require(
                summary.get("ocr_retrieval_enabled")
                is False
                and summary.get(
                    "table_cell_retrieval_enabled"
                ) is False,
                f"Evidence policy mismatch: {name}"
            )

'''

fixed = (
    source[:start]
    + replacement
    + source[end:]
)

# Validate syntax before modifying the script.
compile(fixed, str(path), "exec")

backup = path.with_suffix(".py.policy.bak")

if not backup.exists():
    backup.write_bytes(path.read_bytes())

path.write_text(
    fixed,
    encoding="utf-8"
)

print("STEP 26 EVIDENCE POLICY CORRECTION SUCCESSFUL")
print("Backup:", backup)