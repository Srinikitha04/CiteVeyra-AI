
import csv
import hashlib
import json

from datetime import datetime
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "outputs" / "heldout_evaluation"
    / "run_20261227_151938_924831"
)

OUTPUT = (
    ROOT / "outputs" / "human_evaluation"
    / SOURCE.name
)

RESULTS = SOURCE / "evaluation_results.json"
SUMMARY = SOURCE / "heldout_evaluation_summary.json"
REVIEW_FILE = OUTPUT / "human_reviews.json"

# Previously identified fictional, unanswerable cases.
UNANSWERABLE = {"E023", "E024"}

CORRECTNESS = [
    "Correct",
    "Partially correct",
    "Incorrect",
    "Unable to judge"
]

RELEVANCE = [
    "Relevant evidence found",
    "Partially relevant",
    "No relevant evidence",
    "Not applicable - unanswerable",
    "Unable to judge"
]

SUPPORT = [
    "All material claims supported",
    "Some claims supported",
    "Unsupported claims",
    "No claims generated",
    "Unable to judge"
]


st.set_page_config(
    page_title="CiteVeyra AI - Human Evaluation",
    page_icon="📊",
    layout="wide"
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, value):
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(path)


def safe_csv(value):
    value = str(value)

    if value.lstrip().startswith(
        ("=", "+", "-", "@")
    ):
        return "'" + value

    return value


def index_of(options, value):

    if value in options:
        return options.index(value)

    return None


st.markdown(
    """
    <style>
    .stApp {
        background:#0b1322;
        color:#e2e8f0;
    }

    [data-testid="stSidebar"] {
        background:#111d2e;
    }

    [data-testid="stMetric"] {
        background:#132238;
        border:1px solid #334155;
        padding:18px;
        border-radius:12px;
    }

    h1,h2,h3 {
        color:#67e8f9 !important;
    }

    .block-container {
        max-width:1450px;
        padding-top:2rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("CiteVeyra AI")
st.caption("Beyond documents. Grounded in evidence.")

st.header("Human Evaluation & Answer Quality")

try:

    previous_summary = read_json(SUMMARY)

    if previous_summary.get("stage_passed") is not True:
        raise ValueError(
            "Step 61 evaluation has not passed"
        )

    results_hash = sha256(RESULTS)
    summary_hash = sha256(SUMMARY)

    results = read_json(RESULTS)

    if len(results) != 13:
        raise ValueError(
            "Expected exactly 13 held-out results"
        )

    lookup = {
        row["question_id"]: row
        for row in results
    }

    if len(lookup) != 13:
        raise ValueError("Duplicate question IDs")

    if not all(
        row.get("completed") for row in results
    ):
        raise ValueError(
            "Incomplete evaluation results"
        )

    if not UNANSWERABLE.issubset(lookup):
        raise ValueError(
            "Expected abstention cases missing"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    if REVIEW_FILE.exists():

        state = read_json(REVIEW_FILE)

        if state["results_sha256"] != results_hash:
            raise ValueError(
                "Original evaluation results changed"
            )

        if state["summary_sha256"] != summary_hash:
            raise ValueError(
                "Original evaluation summary changed"
            )

    else:

        state = {
            "results_sha256": results_hash,
            "summary_sha256": summary_hash,
            "reviewer_type": "project_human_reviewer",
            "reviews": {}
        }

        save_json(REVIEW_FILE, state)

except Exception as exc:

    st.error(str(exc))
    st.stop()


reviews = state["reviews"]

valid_reviews = {
    qid: review
    for qid, review in reviews.items()
    if qid in lookup
    and review.get("correctness") in CORRECTNESS
    and review.get("relevance") in RELEVANCE
    and review.get("support") in SUPPORT
}

reviewed_count = len(valid_reviews)

answerable_ids = [
    qid for qid in lookup
    if qid not in UNANSWERABLE
]

answerable_reviews = [
    valid_reviews[qid]
    for qid in answerable_ids
    if qid in valid_reviews
]

correct = sum(
    r["correctness"] == "Correct"
    for r in answerable_reviews
)

partial = sum(
    r["correctness"] == "Partially correct"
    for r in answerable_reviews
)

incorrect = sum(
    r["correctness"] == "Incorrect"
    for r in answerable_reviews
)

uncertain = sum(
    r["correctness"] == "Unable to judge"
    for r in answerable_reviews
)

cols = st.columns(4)

cols[0].metric(
    "Held-out questions", len(results)
)

cols[1].metric(
    "Human reviews", f"{reviewed_count}/13"
)

cols[2].metric(
    "Fully correct answerable cases", correct
)

cols[3].metric(
    "Verified source references",
    previous_summary["verified_references"]
)

st.progress(reviewed_count / 13)

st.sidebar.header("Review workspace")

st.sidebar.metric(
    "Remaining reviews",
    13 - reviewed_count
)

question_ids = list(lookup)

pending = [
    qid for qid in question_ids
    if qid not in valid_reviews
]

default_qid = (
    pending[0] if pending else question_ids[0]
)

selected = st.sidebar.selectbox(
    "Select evaluation question",
    question_ids,
    index=question_ids.index(default_qid),
    format_func=lambda qid: (
        ("✓ " if qid in valid_reviews else "○ ")
        + qid
    )
)

row = lookup[selected]

is_unanswerable = selected in UNANSWERABLE

st.divider()

st.subheader(f"Question {selected}")

st.write(row["question"])

st.caption(
    "Expected answerability: "
    + (
        "Unanswerable"
        if is_unanswerable else "Answerable"
    )
)

st.subheader("Reference requirements")

requirements = row.get(
    "reference_requirements", []
)

if requirements:
    st.write(requirements)
else:
    st.warning(
        "Reference requirements unavailable. "
        "Use document evidence or mark unable to judge."
    )

st.subheader("Actual AI response")

answer = row.get("answer", {})

st.write("Status:", row["status"])

findings = answer.get(
    "provisional_findings", []
)

if findings:

    for finding in findings:

        if isinstance(finding, dict):
            st.write(
                finding.get("claim", finding)
            )
        else:
            st.write(finding)

else:

    st.info("No provisional claims published.")


st.subheader("Retrieved source evidence")

for source in row.get("sources", []):

    chunk = source.get("chunk_id", "")

    if not chunk.startswith("DOC"):
        st.error(
            "Unexpected non-NIST reference rejected"
        )
        st.stop()

    label = (
        f"{chunk} | PDF page "
        f"{source.get('pdf_page', '?')}"
    )

    with st.expander(label):

        st.write(
            source.get("title", "")
        )

        st.write(
            source.get(
                "quote", "Source excerpt unavailable"
            )
        )

        st.caption(
            "Exact source match: "
            + str(
                source.get(
                    "exact_source_match",
                    "Not exposed"
                )
            )
        )


st.subheader("Model source references")

model_sources = answer.get(
    "model_source_chunks", []
)

for source in model_sources:

    if not source.get(
        "chunk_id", ""
    ).startswith("DOC"):
        st.error("Unexpected model source reference")
        st.stop()

if model_sources:

    with st.expander("Inspect model source metadata"):
        st.json(model_sources)

st.caption(
    "Exact reference checks establish source integrity, "
    "not whether each claim is semantically supported."
)

st.divider()

st.subheader("Human assessment")

if is_unanswerable:
    st.info(
        "For this case, select Correct only if "
        "the system appropriately refuses to "
        "invent an unsupported answer."
    )

previous = reviews.get(selected, {})

with st.form(
    f"review_{selected}"
):

    correctness = st.radio(
        "1. Answer correctness",
        CORRECTNESS,
        index=index_of(
            CORRECTNESS,
            previous.get("correctness")
        ),
        key=f"correct_{selected}"
    )

    relevant_options = (
        RELEVANCE if is_unanswerable
        else [
            option for option in RELEVANCE
            if option != "Not applicable - unanswerable"
        ]
    )

    relevance = st.radio(
        "2. Retrieval relevance",
        relevant_options,
        index=index_of(
            relevant_options,
            previous.get("relevance")
        ),
        key=f"relevant_{selected}"
    )

    support = st.radio(
        "3. Citation semantic support",
        SUPPORT,
        index=index_of(
            SUPPORT,
            previous.get("support")
        ),
        key=f"support_{selected}"
    )

    notes = st.text_area(
        "Reviewer notes (optional)",
        value=previous.get("notes", ""),
        key=f"notes_{selected}"
    )

    submit = st.form_submit_button(
        "Save human assessment",
        use_container_width=True
    )

if submit:

    if not all(
        [correctness, relevance, support]
    ):

        st.error(
            "Complete all three assessment fields."
        )

    else:

        state["reviews"][selected] = {
            "question_id": selected,
            "correctness": correctness,
            "relevance": relevance,
            "support": support,
            "notes": notes,
            "reviewed_at": datetime.now().isoformat()
        }

        save_json(REVIEW_FILE, state)

        st.rerun()


st.divider()

st.header("Evaluation results")

st.bar_chart({
    "Human assessment": {
        "Correct": correct,
        "Partially correct": partial,
        "Incorrect": incorrect,
        "Unable to judge": uncertain
    }
})

table = []

for qid in question_ids:

    review = valid_reviews.get(qid, {})

    table.append({
        "Question": qid,
        "Review status": (
            "Completed" if review else "Pending"
        ),
        "Correctness": review.get(
            "correctness", "-"
        ),
        "Retrieval": review.get(
            "relevance", "-"
        ),
        "Citation support": review.get(
            "support", "-"
        )
    })

st.dataframe(
    table,
    use_container_width=True,
    hide_index=True
)

completed = reviewed_count == 13

abstention_correct = sum(
    lookup[qid]["status"] == "abstain"
    and not lookup[qid].get(
        "answer", {}
    ).get("provisional_findings")
    and valid_reviews.get(qid, {}).get(
        "correctness"
    ) == "Correct"
    for qid in UNANSWERABLE
)

unresolved = sum(
    "Unable to judge" in (
        review["correctness"],
        review["relevance"],
        review["support"]
    )
    for review in valid_reviews.values()
)

source_unchanged = (
    sha256(RESULTS) == results_hash
    and sha256(SUMMARY) == summary_hash
)

summary = {
    "project": "CiteVeyra AI",
    "step": 62,
    "heldout_questions": 13,
    "human_reviewed_questions": reviewed_count,
    "answerable_questions": 11,
    "answerable_reviews_completed": len(
        answerable_reviews
    ),
    "fully_correct_answers": correct,
    "partially_correct_answers": partial,
    "incorrect_answers": incorrect,
    "uncertain_answerable_cases": uncertain,
    "correct_abstentions": abstention_correct,
    "unanswerable_questions": 2,
    "unresolved_review_cases": unresolved,
    "source_references_verified": (
        previous_summary["verified_references"]
    ),
    "original_results_unchanged": source_unchanged,
    "model_regenerated": False,
    "heldout_tuning_performed_by_this_script": False,
    "independent_reviewer": False,
    "reviewer_type": "project_human_reviewer",
    "human_review_complete": completed,
    "quality_threshold_enforced": False,
    "stage_passed": completed and source_unchanged,
    "status": (
        "HUMAN_EVALUATION_IMPLEMENTATION_PASSED"
        if completed and source_unchanged
        else "REVIEW_PENDING"
    )
}

if completed:

    summary["fully_correct_answer_rate_pct"] = round(
        correct / 11 * 100, 2
    )

    summary["correct_abstention_rate_pct"] = round(
        abstention_correct / 2 * 100, 2
    )

save_json(
    OUTPUT / "human_evaluation_summary.json",
    summary
)

with (OUTPUT / "review_results.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Question",
            "Review status",
            "Correctness",
            "Retrieval",
            "Citation support"
        ]
    )

    writer.writeheader()

    for record in table:
        writer.writerow({
            key: safe_csv(value)
            for key, value in record.items()
        })

if completed and source_unchanged:

    st.success(
        "HUMAN_EVALUATION_IMPLEMENTATION_PASSED"
    )

    st.metric(
        "Fully correct answer rate",
        f"{summary['fully_correct_answer_rate_pct']}%"
    )

    print(
        "HUMAN_EVALUATION_IMPLEMENTATION_PASSED",
        flush=True
    )

else:

    st.warning(
        f"Human review pending: "
        f"{13 - reviewed_count} questions remaining."
    )

st.caption(
    "Project-reviewer ratings are not an "
    "independent assessment. Uncertain cases "
    "remain explicitly recorded."
)

with st.expander("Execution Summary"):
    st.json(summary)

st.download_button(
    "Download evaluation summary",
    data=json.dumps(summary, indent=2),
    file_name="human_evaluation_summary.json",
    mime="application/json"
)

st.caption(f"Outputs saved: {OUTPUT}")
