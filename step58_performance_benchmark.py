
from __future__ import annotations

import csv
import html
import json
import math
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
import webbrowser

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from step48_rest_api_client import (
    CiteVeyraClient,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "outputs"
    / "performance_benchmark"
)

PROJECT = "CiteVeyra AI"

SEARCH_QUERIES = [

    "zero trust architecture",

    "secure software development practices",

    "cybersecurity incident recovery",

    "artificial intelligence risk management",

    "cybersecurity framework functions",

    "security and privacy controls",

]

ASK_QUESTIONS = [

    "Explain zero trust architecture.",

    "Explain secure software development practices.",

]


def timestamp():

    return datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )


def save_json(path, data):

    Path(path).write_text(

        json.dumps(

            data,

            indent=2,

            ensure_ascii=False,

        ),

        encoding="utf-8",

    )


def available_port():

    with socket.socket() as server:

        server.bind(
            ("127.0.0.1", 0)
        )

        return server.getsockname()[1]


def start_backend(run, port):

    with open(

        run / "backend.log",

        "w",

        encoding="utf-8",

    ) as log:

        process = subprocess.Popen(

            [

                sys.executable,

                str(

                    ROOT

                    / "scripts"

                    / "step47_fastapi_backend.py"

                ),

                "--serve",

                "--port",

                str(port),

            ],

            cwd=str(ROOT),

            stdout=log,

            stderr=subprocess.STDOUT,

        )

    return process


def wait_for_backend(process, port):

    deadline = time.monotonic() + 90

    while time.monotonic() < deadline:

        if process.poll() is not None:

            return False

        try:

            with urllib.request.urlopen(

                f"http://127.0.0.1:{port}/health",

                timeout=2,

            ) as response:

                if response.status == 200:

                    return True

        except Exception:

            time.sleep(0.5)

    return False


def stop_backend(process):

    if process is None:

        return True

    if process.poll() is None:

        process.terminate()

        try:

            process.wait(
                timeout=15
            )

        except subprocess.TimeoutExpired:

            process.kill()

            process.wait(
                timeout=10
            )

    return process.poll() is not None


def percentile(values, percentage):

    if not values:

        return None

    ordered = sorted(
        values
    )

    position = max(

        0,

        math.ceil(

            percentage / 100

            * len(ordered)

        ) - 1,

    )

    return round(

        ordered[position],

        4,

    )


def measure(

    port,

    request_id,

    category,

    operation,

    query=None,

):

    client = CiteVeyraClient(

        port=port,

        timeout=240,

    )

    started = time.perf_counter()

    result = {

        "request_id":
            request_id,

        "category":
            category,

        "operation":
            operation,

        "query":
            query,

        "success":
            False,

        "retrieved_sources":
            0,

        "provisional_findings":
            0,

        "model_called":
            False,

        "error":
            None,

    }

    try:

        if operation == "health":

            response = client.health()

            if not isinstance(
                response,
                dict,
            ):

                raise RuntimeError(

                    "Invalid health response"

                )

        elif operation == "catalog":

            response = (
                client.list_documents()
            )

            if isinstance(
                response,
                list,
            ):

                documents = response

            else:

                documents = response.get(

                    "documents",

                    [],

                )

            result["documents"] = len(
                documents
            )

            if len(documents) != 15:

                raise RuntimeError(

                    "Unexpected document catalog"

                )

        elif operation == "search":

            response = client.search(
                query
            )

            evidence = response.get(

                "evidence",

                [],

            )

            result[
                "retrieved_sources"
            ] = len(evidence)

            if not evidence:

                raise RuntimeError(

                    "No source evidence retrieved"

                )

            result[
                "exact_source_match"
            ] = all(

                bool(

                    item.get(

                        "exact_source_match",

                        item.get(

                            "exact_chunk_match",

                            False,

                        ),

                    )

                )

                for item in evidence

            )

        elif operation == "ask":

            response = client.ask(
                query
            )

            findings = response.get(

                "provisional_findings",

                [],

            )

            result[
                "provisional_findings"
            ] = len(findings)

            result[
                "model_called"
            ] = bool(

                response.get(

                    "model_called",

                    False,

                )

            )

            if not result["model_called"]:

                raise RuntimeError(

                    "Real model execution not established"

                )

            if response.get(

                "automatic_factual_answer_publication"

            ) is not False:

                raise RuntimeError(

                    "Provisional publication policy mismatch"

                )

        else:

            raise ValueError(

                "Unsupported benchmark operation"

            )

        result["success"] = True

    except Exception as error:

        result["error"] = str(
            error
        )

    result["latency_seconds"] = round(

        time.perf_counter() - started,

        4,

    )

    return result


def print_result(result):

    status = (

        "PASS"

        if result["success"]

        else "FAIL"

    )

    print(

        f"{status} | "

        f"{result['request_id']} | "

        f"{result['operation']} | "

        f"{result['latency_seconds']:.4f} sec",

        flush=True,

    )

    if result["error"]:

        print(

            f"  Error: {result['error']}"

        )


def latency_statistics(records, category):

    selected = [

        row["latency_seconds"]

        for row in records

        if (

            row["category"] == category

            and row["success"]

        )

    ]

    if not selected:

        return {

            "samples": 0,

            "mean_seconds": None,

            "min_seconds": None,

            "max_seconds": None,

            "p50_seconds": None,

            "p95_seconds": None,

        }

    return {

        "samples":
            len(selected),

        "mean_seconds":
            round(
                statistics.mean(selected),
                4,
            ),

        "min_seconds":
            round(min(selected), 4),

        "max_seconds":
            round(max(selected), 4),

        "p50_seconds":
            round(
                statistics.median(selected),
                4,
            ),

        "p95_seconds":
            percentile(selected, 95),

    }


def write_csv(path, records):

    fields = sorted({

        key

        for record in records

        for key in record.keys()

    })

    with open(

        path,

        "w",

        encoding="utf-8-sig",

        newline="",

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields,

        )

        writer.writeheader()

        writer.writerows(
            records
        )


def create_dashboard(
    path,
    summary,
    records,
):

    metric_rows = []

    for category, values in (

        summary["latency_statistics"].items()

    ):

        metric_rows.append(

            "<tr>"

            f"<td>{html.escape(category)}</td>"

            f"<td>{values['samples']}</td>"

            f"<td>{values['mean_seconds']}</td>"

            f"<td>{values['p50_seconds']}</td>"

            f"<td>{values['p95_seconds']}</td>"

            f"<td>{values['max_seconds']}</td>"

            "</tr>"

        )

    request_rows = []

    for record in records:

        label = (

            "PASS"

            if record["success"]

            else "FAIL"

        )

        color = (

            "#4ade80"

            if record["success"]

            else "#f87171"

        )

        request_rows.append(

            "<tr>"

            f"<td>{record['request_id']}</td>"

            f"<td>{record['category']}</td>"

            f"<td>{html.escape(str(record['query'] or '-'))}</td>"

            f"<td>{record['latency_seconds']:.4f}</td>"

            f"<td style='color:{color}'>"

            f"{label}</td>"

            "</tr>"

        )

    stats = summary[
        "latency_statistics"
    ]

    max_latency = max(

        [

            values["mean_seconds"] or 0

            for values in stats.values()

        ]

        + [0.0001]

    )

    chart = []

    for category, values in stats.items():

        value = values[
            "mean_seconds"
        ]

        if value is None:

            continue

        width = (

            value / max_latency * 100

        )

        chart.append(

            f"<p>{html.escape(category)}"

            f" — {value:.4f} seconds</p>"

            "<div class='track'>"

            f"<div class='bar' "

            f"style='width:{width:.2f}%'>"

            "</div></div>"

        )

    dashboard = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1">
<title>CiteVeyra AI Performance Benchmark</title>
<style>
body {{
    background: #0b1322;
    color: #e2e8f0;
    font-family: Arial, sans-serif;
    margin: 0;
}}
main {{
    max-width: 1350px;
    margin: auto;
    padding: 32px;
}}
h1 {{
    color: #67e8f9;
    margin-bottom: 5px;
}}
.muted {{
    color: #94a3b8;
}}
.grid {{
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(200px,1fr));
    gap: 16px;
    margin: 24px 0;
}}
.card {{
    background: #132238;
    padding: 20px;
    border: 1px solid #29405c;
    border-radius: 12px;
}}
.value {{
    font-size: 32px;
    color: #67e8f9;
    font-weight: bold;
    margin-top: 10px;
}}
table {{
    background: #111d2d;
    border-collapse: collapse;
    width: 100%;
    margin-bottom: 25px;
}}
th, td {{
    text-align: left;
    padding: 13px;
    border-bottom: 1px solid #29384a;
}}
th {{
    background: #1b2d44;
}}
.track {{
    background: #26374b;
    border-radius: 8px;
    height: 16px;
}}
.bar {{
    background: #22d3ee;
    border-radius: 8px;
    height: 16px;
}}
.status {{
    background: #123325;
    color: #86efac;
    padding: 15px;
    border-radius: 8px;
}}
.note {{
    color: #fde68a;
    background: #302919;
    padding: 16px;
    border-radius: 8px;
    line-height: 1.6;
}}
</style>
</head>

<body>
<main>

<h1>CiteVeyra AI</h1>
<p class="muted">
Beyond documents. Grounded in evidence.
</p>

<h2>Performance Benchmark</h2>

<div class="status">
{html.escape(summary["status"])}
</div>

<div class="grid">

<div class="card">
HTTP requests
<div class="value">
{summary["total_requests"]}
</div>
</div>

<div class="card">
Successful requests
<div class="value">
{summary["successful_requests"]}
</div>
</div>

<div class="card">
Success rate
<div class="value">
{summary["success_rate_pct"]}%
</div>
</div>

<div class="card">
Concurrent requests / second
<div class="value">
{summary["concurrent_throughput_rps"]}
</div>
</div>

</div>

<h2>Mean response latency</h2>

<div class="card">
{''.join(chart)}
</div>

<h2>Latency statistics (seconds)</h2>

<table>
<tr>
<th>Category</th>
<th>Samples</th>
<th>Mean</th>
<th>P50</th>
<th>P95</th>
<th>Maximum</th>
</tr>
{''.join(metric_rows)}
</table>

<h2>Individual request results</h2>

<table>
<tr>
<th>ID</th>
<th>Category</th>
<th>Query</th>
<th>Seconds</th>
<th>Result</th>
</tr>
{''.join(request_rows)}
</table>

<p class="note">
These measurements are from a small local benchmark.
They are not production-scale load tests.
P95 estimates have limited reliability with small
sample counts. Retrieval latency does not establish
retrieval accuracy or factual answer quality.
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

        "run_" + timestamp()

    )

    run.mkdir(

        parents=True,

        exist_ok=True,

    )

    process = None

    records = []

    errors = []

    backend_started = False

    startup_seconds = None

    throughput = 0.0

    concurrent_seconds = None

    print("=" * 70)

    print("CITEVEYRA AI")

    print("STEP 58 - PERFORMANCE BENCHMARK")

    print("=" * 70)

    try:

        port = available_port()

        startup = time.perf_counter()

        process = start_backend(

            run,

            port,

        )

        backend_started = (

            wait_for_backend(
                process,
                port,
            )

        )

        startup_seconds = round(

            time.perf_counter() - startup,

            4,

        )

        if not backend_started:

            raise RuntimeError(

                "Benchmark backend startup failed"

            )

        print(

            f"PASS - Backend startup: "

            f"{startup_seconds} seconds"

        )

        # Three measured health requests.

        for i in range(3):

            result = measure(

                port,

                f"H{i + 1:02d}",

                "Health check",

                "health",

            )

            records.append(result)

            print_result(result)

        # First catalog load:
        # Includes lazy initialization where applicable.

        result = measure(

            port,

            "C01",

            "Initial catalog load",

            "catalog",

        )

        records.append(result)

        print_result(result)

        # Sequential real search requests.

        for i, query in enumerate(

            SEARCH_QUERIES,

            start=1,

        ):

            result = measure(

                port,

                f"S{i:02d}",

                "Sequential retrieval",

                "search",

                query,

            )

            records.append(result)

            print_result(result)

        # Three real concurrent search requests.

        print(

            "\nRunning three concurrent requests..."

        )

        concurrent_started = (

            time.perf_counter()

        )

        with ThreadPoolExecutor(

            max_workers=3

        ) as executor:

            futures = [

                executor.submit(

                    measure,

                    port,

                    f"P{i:02d}",

                    "Concurrent retrieval",

                    "search",

                    query,

                )

                for i, query in enumerate(

                    SEARCH_QUERIES[:3],

                    start=1,

                )

            ]

            parallel = [

                future.result()

                for future in futures

            ]

        concurrent_seconds = round(

            time.perf_counter()

            - concurrent_started,

            4,

        )

        for result in parallel:

            records.append(result)

            print_result(result)

        if concurrent_seconds > 0:

            throughput = round(

                sum(

                    row["success"]

                    for row in parallel

                )

                / concurrent_seconds,

                4,

            )

        # Real local LLM generation.

        print(

            "\nRunning local LLM requests..."

        )

        for i, question in enumerate(

            ASK_QUESTIONS,

            start=1,

        ):

            result = measure(

                port,

                f"A{i:02d}",

                "Local LLM generation",

                "ask",

                question,

            )

            records.append(result)

            print_result(result)

    except Exception as error:

        errors.append(str(error))

        print(f"ERROR: {error}")

    finally:

        stopped = stop_backend(
            process
        )

    successful = sum(

        bool(record["success"])

        for record in records

    )

    total = len(records)

    expected_requests = 15

    categories = [

        "Health check",

        "Initial catalog load",

        "Sequential retrieval",

        "Concurrent retrieval",

        "Local LLM generation",

    ]

    latency_stats = {

        category:

        latency_statistics(

            records,

            category,

        )

        for category in categories

    }

    real_searches = [

        row

        for row in records

        if row["operation"] == "search"

        and row["success"]

    ]

    real_generations = [

        row

        for row in records

        if row["operation"] == "ask"

        and row["success"]

        and row["model_called"]

    ]

    passed = (

        backend_started

        and total == expected_requests

        and successful == expected_requests

        and len(real_searches) == 9

        and len(real_generations) == 2

        and stopped

        and not errors

    )

    status = (

        "PERFORMANCE_BENCHMARK_IMPLEMENTATION_PASSED"

        if passed

        else "REVIEW_REQUIRED"

    )

    summary = {

        "project":
            PROJECT,

        "step":
            58,

        "backend_started":
            backend_started,

        "backend_startup_seconds":
            startup_seconds,

        "expected_requests":
            expected_requests,

        "total_requests":
            total,

        "successful_requests":
            successful,

        "failed_requests":
            total - successful,

        "success_rate_pct":

            round(

                successful / total * 100,

                2,

            )

            if total else 0,

        "real_retrieval_requests":
            len(real_searches),

        "real_llm_requests":
            len(real_generations),

        "retrieved_sources_total":

            sum(

                row["retrieved_sources"]

                for row in real_searches

            ),

        "provisional_findings_total":

            sum(

                row["provisional_findings"]

                for row in real_generations

            ),

        "concurrent_workers":
            3,

        "concurrent_batch_seconds":
            concurrent_seconds,

        "concurrent_throughput_rps":
            throughput,

        "latency_statistics":
            latency_stats,

        "backend_stopped":
            stopped,

        "private_documents_benchmarked":
            False,

        "heldout_questions_used":
            0,

        "production_load_testing_completed":
            False,

        "independent_semantic_accuracy_evaluated":
            False,

        "automatic_factual_answer_publication":
            False,

        "public_network_exposure":
            False,

        "stage_passed":
            passed,

        "status":
            status,

        "errors":
            errors,

        "processing_seconds":

            round(

                time.monotonic() - started,

                2,

            ),

    }

    save_json(

        run / "benchmark_results.json",

        records,

    )

    save_json(

        run / "benchmark_summary.json",

        summary,

    )

    if records:

        write_csv(

            run / "benchmark_metrics.csv",

            records,

        )

    dashboard = (

        run / "performance_dashboard.html"

    )

    create_dashboard(

        dashboard,

        summary,

        records,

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

        dashboard.resolve().as_uri()

    )


if __name__ == "__main__":

    main()
