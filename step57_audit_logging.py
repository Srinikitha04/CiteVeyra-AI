
from __future__ import annotations

import copy
import hashlib
import html
import json
import time
import webbrowser

from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "audit_logging"

PROJECT = "CiteVeyra AI"

GENESIS = "0" * 64

ALLOWED_OPERATIONS = {

    "nist_catalog",

    "nist_search",

    "private_upload",

    "private_index_refresh",

    "private_ask",

    "nist_pdf_view",

    "private_pdf_view",

    "nist_citation_verified",

    "private_citation_verified",

    "nist_reference_opened",

    "private_reference_opened",

    "nist_highlight_rendered",

    "private_highlight_rendered",

    "nist_report_exported",

    "private_report_exported",

}

STAGES = [

    {

        "step": 54,

        "folder": "citation_pdf_viewer",

        "summary":
            "citation_pdf_viewer_summary.json",

        "events":
            "viewer_events.jsonl",

    },

    {

        "step": 55,

        "folder": "integrated_citations",

        "summary":
            "integrated_citation_summary.json",

        "events":
            "citation_events.jsonl",

    },

    {

        "step": 56,

        "folder": "evidence_report_export",

        "summary":
            "evidence_export_summary.json",

        "events":
            "export_events.jsonl",

    },

]


def sha256_bytes(data):

    return hashlib.sha256(
        data
    ).hexdigest()


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(

            lambda: file.read(
                1024 * 1024
            ),

            b"",

        ):

            digest.update(block)

    return digest.hexdigest()


def canonical_json(value):

    return json.dumps(

        value,

        sort_keys=True,

        separators=(",", ":"),

        ensure_ascii=False,

        allow_nan=False,

    ).encode("utf-8")


def record_hash(record):

    payload = {

        key: value

        for key, value
        in record.items()

        if key != "record_hash"

    }

    return sha256_bytes(
        canonical_json(payload)
    )


def write_json(path, data):

    Path(path).write_text(

        json.dumps(

            data,

            indent=2,

            ensure_ascii=False,

        ),

        encoding="utf-8",

    )


def read_json(path):

    return json.loads(

        Path(path).read_text(
            encoding="utf-8"
        )

    )


def write_jsonl(path, records):

    with open(

        path,

        "w",

        encoding="utf-8",

    ) as file:

        for record in records:

            file.write(

                json.dumps(
                    record,
                    ensure_ascii=False,
                )

                + "\n"

            )


def read_jsonl(path):

    with open(

        path,

        encoding="utf-8",

    ) as file:

        return [

            json.loads(line)

            for line in file

            if line.strip()

        ]


def latest_successful_run(config):

    folder = (

        ROOT

        / "outputs"

        / config["folder"]

    )

    if not folder.exists():

        raise RuntimeError(

            f"Step {config['step']} outputs missing"

        )

    for directory in sorted(

        folder.glob("run_*"),

        reverse=True,

    ):

        summary_path = (

            directory

            / config["summary"]

        )

        events_path = (

            directory

            / config["events"]

        )

        if not (

            summary_path.exists()

            and events_path.exists()

        ):

            continue

        summary = read_json(

            summary_path

        )

        if (

            summary.get("step")

            == config["step"]

            and summary.get("stage_passed")

            is True

        ):

            return (

                directory,

                summary,

                summary_path,

                events_path,

            )

    raise RuntimeError(

        f"No successful Step {config['step']} run"

    )


def validate_operation(operation):

    if operation not in ALLOWED_OPERATIONS:

        raise ValueError(

            "Unknown audit operation"

        )


def normalize_event(
    event,
    step,
    run_id,
    event_index,
):

    operation = event.get(
        "operation"
    )

    validate_operation(
        operation
    )

    event_time = event.get(
        "time"
    )

    if not isinstance(
        event_time,
        str,
    ):

        raise ValueError(
            "Missing event timestamp"
        )

    datetime.fromisoformat(
        event_time
    )

    collection = (

        "Private"

        if operation.startswith(
            "private_"
        )

        else "NIST"

    )

    # Only explicitly allowed audit fields.
    # No document text, queries, names,
    # filenames or absolute paths are copied.

    return {

        "event_time":
            event_time,

        "step":
            step,

        "run_id":
            run_id,

        "operation":
            operation,

        "collection":
            collection,

        "source_event_index":
            event_index,

        "origin":
            "Recorded local application event",

    }


def import_real_events():

    events = []

    provenance = []

    stage_checks = {}

    for config in STAGES:

        (

            directory,

            summary,

            summary_path,

            events_path,

        ) = latest_successful_run(
            config
        )

        raw_events = read_jsonl(
            events_path
        )

        operations = set()

        for index, item in enumerate(
            raw_events,
            start=1,
        ):

            event = normalize_event(

                item,

                config["step"],

                directory.name,

                index,

            )

            events.append(
                event
            )

            operations.add(

                event["operation"]

            )

        required = set(

            summary[
                "required_ui_operations"
            ]

        )

        reported = set(

            summary[
                "successful_ui_operations"
            ]

        )

        matched = (

            required.issubset(
                operations
            )

            and

            reported == operations

        )

        stage_checks[

            f"step_{config['step']}_events_match_summary"

        ] = matched

        provenance.append({

            "step":
                config["step"],

            "run_id":
                directory.name,

            "summary_file":
                summary_path.name,

            "summary_sha256":
                sha256_file(summary_path),

            "event_file":
                events_path.name,

            "event_sha256":
                sha256_file(events_path),

            "events_imported":
                len(raw_events),

            "operations_verified":
                sorted(operations),

        })

    events.sort(

        key=lambda item: (

            item["step"],

            item["source_event_index"],

        )

    )

    return (

        events,

        provenance,

        stage_checks,

    )


def build_chain(events):

    ledger = []

    previous = GENESIS

    for sequence, event in enumerate(

        events,

        start=1,

    ):

        record = {

            "sequence":
                sequence,

            "previous_hash":
                previous,

            **event,

        }

        record["record_hash"] = (

            record_hash(record)

        )

        ledger.append(
            record
        )

        previous = record[
            "record_hash"
        ]

    return ledger


def make_anchor(ledger):

    return {

        "project":
            PROJECT,

        "record_count":
            len(ledger),

        "genesis_hash":
            GENESIS,

        "head_hash":

            ledger[-1]["record_hash"]

            if ledger

            else GENESIS,

    }


def verify_chain(ledger, anchor):

    if (

        anchor.get("record_count")

        != len(ledger)

    ):

        return False

    previous = GENESIS

    for sequence, record in enumerate(

        ledger,

        start=1,

    ):

        if (

            record.get("sequence")

            != sequence

        ):

            return False

        if (

            record.get("previous_hash")

            != previous

        ):

            return False

        if (

            record.get("record_hash")

            != record_hash(record)

        ):

            return False

        previous = record[
            "record_hash"
        ]

    return (

        anchor.get("genesis_hash")
        == GENESIS

        and

        anchor.get("head_hash")
        == previous

    )


def rejection_test(function):

    try:

        function()

    except (

        ValueError,

        TypeError,

    ):

        return True

    return False


def controlled_tests(

    real_events,

    ledger,

    anchor,

    stage_checks,

):

    modified = copy.deepcopy(
        ledger
    )

    modified[0]["operation"] = (

        "private_report_exported"

        if modified[0]["operation"]
        != "private_report_exported"

        else "nist_report_exported"

    )

    reordered = copy.deepcopy(
        ledger
    )

    reordered[0], reordered[1] = (

        reordered[1],

        reordered[0],

    )

    deleted = copy.deepcopy(
        ledger[:-1]
    )

    inserted = copy.deepcopy(
        ledger
    )

    inserted.append(
        copy.deepcopy(
            ledger[-1]
        )
    )

    broken_link = copy.deepcopy(
        ledger
    )

    broken_link[1][
        "previous_hash"
    ] = "f" * 64

    # Recompute the entire chain after tampering.
    # The original trust anchor should no longer match.

    changed_events = copy.deepcopy(
        real_events
    )

    changed_events[0]["event_time"] = (

        "2000-01-01T00:00:00"

    )

    recomputed = build_chain(
        changed_events
    )

    tests = {

        **stage_checks,

        "valid_hash_chain":

            verify_chain(
                ledger,
                anchor,
            ),

        "modified_event_detected":

            not verify_chain(
                modified,
                anchor,
            ),

        "reordered_events_detected":

            not verify_chain(
                reordered,
                anchor,
            ),

        "deleted_event_detected":

            not verify_chain(
                deleted,
                anchor,
            ),

        "inserted_event_detected":

            not verify_chain(
                inserted,
                anchor,
            ),

        "broken_chain_link_detected":

            not verify_chain(
                broken_link,
                anchor,
            ),

        "recomputed_chain_against_original_anchor":

            not verify_chain(
                recomputed,
                anchor,
            ),

        "deterministic_hashing":

            build_chain(real_events)

            == ledger,

        "unknown_operation_rejected":

            rejection_test(

                lambda: validate_operation(

                    "delete_documents"

                )

            ),

        "raw_document_text_excluded":

            all(

                set(record.keys())

                == {

                    "sequence",

                    "previous_hash",

                    "record_hash",

                    "event_time",

                    "step",

                    "run_id",

                    "operation",

                    "collection",

                    "source_event_index",

                    "origin",

                }

                for record in ledger

            ),

    }

    return tests


def create_dashboard(
    path,
    summary,
    ledger,
    tests,
):

    rows = []

    for record in ledger:

        collection = html.escape(
            record["collection"]
        )

        color = (

            "#a78bfa"

            if collection == "Private"

            else "#67e8f9"

        )

        rows.append(

            "<tr>"

            f"<td>{record['sequence']}</td>"

            f"<td>{record['step']}</td>"

            f"<td>{html.escape(record['event_time'])}</td>"

            f"<td>{html.escape(record['operation'])}</td>"

            f"<td style='color:{color}'>"

            f"{collection}</td>"

            f"<td><code>"

            f"{record['record_hash'][:18]}...</code></td>"

            "</tr>"

        )

    test_rows = []

    for name, passed in tests.items():

        label = (

            "PASS"

            if passed

            else "FAIL"

        )

        color = (

            "#4ade80"

            if passed

            else "#f87171"

        )

        test_rows.append(

            "<tr>"

            f"<td>{html.escape(name)}</td>"

            f"<td style='color:{color}'>"

            f"{label}</td>"

            "</tr>"

        )

    dashboard = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1">
<title>CiteVeyra AI - Audit Trail</title>
<style>
* {{
    box-sizing: border-box;
}}
body {{
    margin: 0;
    background: #0b1322;
    color: #e2e8f0;
    font-family: Arial, sans-serif;
}}
main {{
    max-width: 1400px;
    margin: auto;
    padding: 32px;
}}
h1 {{
    color: #67e8f9;
    margin-bottom: 4px;
}}
p {{
    line-height: 1.6;
}}
.muted {{
    color: #94a3b8;
}}
.metrics {{
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px;
    margin: 26px 0;
}}
.card {{
    background: #132238;
    border: 1px solid #29405c;
    border-radius: 12px;
    padding: 20px;
}}
.value {{
    color: #67e8f9;
    font-size: 32px;
    font-weight: bold;
    margin-top: 8px;
}}
.status {{
    background: #123325;
    color: #86efac;
    padding: 16px;
    border-radius: 8px;
}}
.table-wrap {{
    overflow-x: auto;
}}
table {{
    width: 100%;
    border-collapse: collapse;
    background: #111d2d;
    margin-bottom: 30px;
}}
th,td {{
    padding: 12px;
    border-bottom: 1px solid #29384a;
    text-align: left;
    font-size: 14px;
}}
th {{
    background: #1b2d44;
    color: #cbd5e1;
}}
code {{
    color: #93c5fd;
    overflow-wrap: anywhere;
}}
.note {{
    background: #302919;
    padding: 16px;
    border-radius: 8px;
    color: #fde68a;
}}
</style>
</head>
<body>
<main>
<h1>CiteVeyra AI</h1>
<p class="muted">
Beyond documents. Grounded in evidence.
</p>

<h2>Audit Logging &amp; Traceability</h2>

<div class="status">
{html.escape(summary["status"])}
</div>

<div class="metrics">

<div class="card">
Recorded events
<div class="value">
{summary["audit_events"]}
</div>
</div>

<div class="card">
Source stages
<div class="value">
{summary["source_stages"]}
</div>
</div>

<div class="card">
NIST events
<div class="value">
{summary["nist_events"]}
</div>
</div>

<div class="card">
Private operations
<div class="value">
{summary["private_events"]}
</div>
</div>

<div class="card">
Controlled tests
<div class="value">
{summary["controlled_tests_passed"]}/{len(tests)}
</div>
</div>

</div>

<h2>Recorded audit trail</h2>

<div class="table-wrap">
<table>
<thead>
<tr>
<th>Sequence</th>
<th>Step</th>
<th>Recorded time</th>
<th>Operation</th>
<th>Collection</th>
<th>Record hash</th>
</tr>
</thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</div>

<h2>Audit integrity validation</h2>

<table>
<tr>
<th>Validation</th>
<th>Result</th>
</tr>
{''.join(test_rows)}
</table>

<h2>Audit trust anchor</h2>

<div class="card">
<code>{summary["head_hash"]}</code>
</div>

<p class="note">
The audit chain detects changes when compared
with a trusted original anchor.
It is not an externally signed or immutable log.
An attacker who controls both the ledger and
anchor may replace both.
</p>

<p class="muted">
This ledger imports existing application events.
Continuous live logging and independent semantic
accuracy evaluation are not established here.
</p>

</main>
</body>
</html>
"""

    path.write_text(

        dashboard,

        encoding="utf-8",

    )


def main():

    started = time.monotonic()

    run = OUTPUT / (

        "run_"

        + datetime.now().strftime(

            "%Y%m%d_%H%M%S_%f"

        )

    )

    run.mkdir(

        parents=True,

        exist_ok=True,

    )

    print("=" * 60)

    print("CITEVEYRA AI")

    print(
        "STEP 57 - AUDIT LOGGING & TRACEABILITY"
    )

    print("=" * 60)

    (

        events,

        provenance,

        stage_checks,

    ) = import_real_events()

    if len(events) < 2:

        raise RuntimeError(

            "Insufficient recorded audit events"

        )

    ledger = build_chain(
        events
    )

    anchor = make_anchor(
        ledger
    )

    tests = controlled_tests(

        events,

        ledger,

        anchor,

        stage_checks,

    )

    ledger_path = (

        run

        / "audit_ledger.jsonl"

    )

    anchor_path = (

        run

        / "audit_anchor.json"

    )

    write_jsonl(

        ledger_path,

        ledger,

    )

    write_json(

        anchor_path,

        anchor,

    )

    write_json(

        run / "audit_provenance.json",

        provenance,

    )

    tests["persisted_ledger_verified"] = (

        verify_chain(

            read_jsonl(ledger_path),

            read_json(anchor_path),

        )

    )

    for name, passed in tests.items():

        print(

            f"{'PASS' if passed else 'FAIL'}"

            f" - {name}"

        )

    nist_count = sum(

        record["collection"] == "NIST"

        for record in ledger

    )

    private_count = sum(

        record["collection"] == "Private"

        for record in ledger

    )

    passed = all(
        tests.values()
    )

    status = (

        "AUDIT_LOGGING_IMPLEMENTATION_PASSED"

        if passed

        else "REVIEW_REQUIRED"

    )

    summary = {

        "project":
            PROJECT,

        "step":
            57,

        "source_stages":
            len(STAGES),

        "audit_events":
            len(ledger),

        "nist_events":
            nist_count,

        "private_events":
            private_count,

        "controlled_tests":
            tests,

        "controlled_tests_passed":

            sum(
                bool(value)
                for value in tests.values()
            ),

        "controlled_tests_total":
            len(tests),

        "real_existing_events_imported":
            True,

        "hash_algorithm":
            "SHA-256",

        "hash_chain_verified":
            passed,

        "head_hash":
            anchor["head_hash"],

        "ledger_file_sha256":
            sha256_file(ledger_path),

        "raw_private_document_text_exported":
            False,

        "existing_source_logs_modified":
            False,

        "continuous_live_logging":
            False,

        "external_anchor_signature":
            False,

        "immutable_storage_implemented":
            False,

        "public_network_exposure":
            False,

        "independent_semantic_accuracy_evaluated":
            False,

        "stage_passed":
            passed,

        "status":
            status,

        "processing_seconds":

            round(

                time.monotonic() - started,

                2,

            ),

    }

    write_json(

        run / "audit_summary.json",

        summary,

    )

    dashboard_path = (

        run / "audit_dashboard.html"

    )

    create_dashboard(

        dashboard_path,

        summary,

        ledger,

        tests,

    )

    print(

        json.dumps(

            summary,

            indent=2,

        )

    )

    print(status)

    print(

        f"Outputs saved: {run}"

    )

    webbrowser.open(

        dashboard_path.resolve().as_uri()

    )


if __name__ == "__main__":

    main()
