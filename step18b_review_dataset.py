import argparse
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import step18_evaluation_dataset as stage


ROOT = Path(__file__).resolve().parents[1]

RUN = (
    ROOT / "outputs" / "evaluation_dataset"
    / "run_20261225_154308_763244"
)

DRAFT = RUN / "evaluation_draft.json"

EXPECTED_HASH = (
    "38f5c535e160f72ffde8ff34d92e516bcea4c8a3d7f21da155f11d754d46e8dc"
)


# Reviewed reference answers and exact candidate word offsets.
# Offsets are zero-based; end offsets are exclusive.

REVIEWS = {
    "E002": (
        "Confabulation occurs when generative AI confidently "
        "produces false or erroneous information. It can also "
        "include outputs that contradict the prompt or earlier "
        "statements.",
        [("DOC002_P0010_F0001", 2, 57)]
    ),

    "E003": (
        "Implementation Tiers characterize how an organization "
        "views and manages cybersecurity risk, ranging from "
        "Partial to Adaptive. They describe increasing rigor "
        "and integration with organizational risk management.",
        [("DOC003_P0015_F0003", 49, 120)]
    ),

    "E004": (
        "GOVERN establishes, communicates and monitors "
        "cybersecurity risk strategy, expectations and policy. "
        "It guides the priorities of the other five CSF functions "
        "according to organizational mission and stakeholder needs.",
        [("DOC004_P0008_F0001", 147, 193)]
    ),

    "E005": (
        "Risk assessments identify, estimate and prioritize risks "
        "to support informed decisions and risk responses. They "
        "consider threats, vulnerabilities, potential impacts "
        "and the likelihood of harm.",
        [("DOC005_P0010_F0002", 61, 179)]
    ),

    "E006": (
        "The Prepare step establishes essential activities at "
        "organizational, mission or business-process, and "
        "information-system levels so security and privacy risks "
        "can be managed through the RMF.",
        [("DOC006_P0030_F0001", 62, 105)]
    ),

    "E007": (
        "The three levels are Tier 1: Organization; "
        "Tier 2: Mission or Business Process; "
        "and Tier 3: Information System.",
        [("DOC007_P0015_F0001", 52, 79)]
    ),

    "E008": (
        "Least privilege limits users and processes acting for "
        "users to authorized access that is necessary to perform "
        "their assigned organizational tasks.",
        [("DOC008_P0063_F0002", 80, 107)]
    ),

    "E009": (
        "The three assessment methods are examine, interview "
        "and test.",
        [("DOC009_P0718_F0001", 28, 53)]
    ),

    "E010": (
        "Lessons from activities across the incident-response "
        "and cybersecurity functions should be analyzed and "
        "prioritized, then fed back into those functions to "
        "support continuous improvement.",
        [("DOC010_P0013_F0002", 113, 140)]
    ),

    "E011": (
        "Zero Trust assumes that attackers may already be "
        "present and that an enterprise-owned network is not "
        "inherently trustworthy. Access must be limited to "
        "necessary resources, with authentication and "
        "authorization based on identity and security posture.",
        [("DOC011_P0010_F0002", 14, 118)]
    ),

    "E012": (
        "The four SSDF practice groups are Prepare the "
        "Organization (PO), Protect the Software (PS), "
        "Produce Well-Secured Software (PW), and Respond "
        "to Vulnerabilities (RV).",
        [("DOC012_P0013_F0001", 46, 159)]
    ),

    "E015": (
        "Cybersecurity risk registers document risks and "
        "support aggregation of lower-level system and "
        "organizational risk information at the enterprise level.",
        [("DOC015_P0004_F0001", 90, 130)]
    ),

    "E016": (
        "The 2018 framework uses Current and Target Profiles "
        "to identify opportunities for improving cybersecurity "
        "posture. The 2024 framework similarly describes current "
        "and target posture using Core outcomes and emphasizes "
        "tailoring, assessment, prioritization and communication "
        "based on mission, stakeholders and threats.",
        [
            ("DOC003_P0011_F0002", 31, 59),
            ("DOC004_P0011_F0001", 32, 93),
        ]
    ),

    "E017": (
        "A control catalog provides safeguards and measures "
        "for addressing security and privacy risks. An assessment "
        "procedure specifies objectives, methods and objects "
        "for evaluating controls and producing findings about "
        "their effectiveness.",
        [
            ("DOC008_P0029_F0001", 59, 106),
            ("DOC009_P0022_F0001", 63, 161),
        ]
    ),

    "E018": (
        "The Generative AI Profile applies the broader AI RMF "
        "functions, categories and subcategories to generative "
        "AI. It is a technology-specific implementation of "
        "the framework that considers user requirements, "
        "risk tolerance and resources across use cases.",
        [
            ("DOC001_P0039_F0001", 6, 58),
            ("DOC002_P0005_F0001", 77, 117),
        ]
    ),

    "E019": (
        "Risk assessment results should be communicated to "
        "decision makers and shared with other risk management "
        "activities. Cybersecurity risk registers provide a "
        "formal mechanism for communicating that information "
        "to ERM decision makers and for aggregating and "
        "prioritizing risks into enterprise risk profiles.",
        [
            ("DOC005_P0046_F0001", 16, 94),
            ("DOC015_P0010_F0003", 76, 134),
        ]
    ),

    "E020": (
        "Zero Trust determines resource access using dynamic "
        "policies that consider identity, application, device "
        "state and contextual attributes. The SSDF recommends "
        "protecting all software components from unauthorized "
        "access and tampering.",
        [
            ("DOC011_P0015_F0003", 41, 67),
            ("DOC012_P0008_F0001", 93, 106),
        ]
    ),
}


REJECTIONS = {
    "E001": (
        "Candidate excerpts address measurement and tolerance "
        "separately. A single allowed evidence span does not "
        "adequately support the complete comparison."
    ),

    "E013": (
        "Available candidates do not sufficiently explain "
        "the specific role of assurance."
    ),

    "E014": (
        "Available candidates mention the three identity "
        "functions without adequately defining all three."
    ),
}


NEGATIVE_ANSWERS = {
    "E021": "The fictional corporation's exact training expenditure",
    "E022": "The fictional company's private incident identifier",
    "E023": "The fictional security director's personal mobile number",
    "E024": "The fictional company's exact security engineer count",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=True),
        encoding="utf-8"
    )


def prepare_review():

    require(DRAFT.exists(), "Evaluation draft not found")

    digest = sha256(DRAFT)

    require(
        digest == EXPECTED_HASH,
        "Draft differs from the reviewed file"
    )

    draft = json.loads(
        DRAFT.read_text(encoding="utf-8")
    )

    questions = draft["questions"]

    require(len(questions) == 24, "Unexpected question count")

    print("Checking original corpus and Step 17 artifacts...")

    rows, _ = stage.upstream()

    lookup = {
        c["chunk_id"]: c
        for c in rows["fixed_words"]
    }

    probes = stage.s14.make_probes(rows["fixed_words"])

    prior = [
        {
            "run_id": p["expected_run_id"],
            "run_word_start": p["expected_start"],
            "run_word_end_exclusive": p["expected_end"],
        }
        for p in probes
    ]

    decisions = []
    evidence_spans = []
    dashboard_records = []
    conflicts = []

    for q in questions:

        qid = q["question_id"]

        decision = {
            "question_id": qid,
            "status": "approved",
            "reference_answer": "",
            "notes": "",
            "evidence": [],
        }

        sources = []

        if qid in REJECTIONS:

            decision["status"] = "rejected"
            decision["notes"] = REJECTIONS[qid]

        elif qid in NEGATIVE_ANSWERS:

            decision["reference_answer"] = (
                NEGATIVE_ANSWERS[qid]
                + " cannot be established from the supplied NIST documents. "
                "There is insufficient information to answer."
            )

            decision["notes"] = (
                "Synthetic unanswerable evaluation question about "
                "a fictional organization. Do not invent the requested fact."
            )

        else:

            require(qid in REVIEWS, "Missing review: " + qid)

            answer, selections = REVIEWS[qid]

            decision["reference_answer"] = answer
            decision["notes"] = (
                "AI-assisted semantic review of actual candidate text. "
                "Original PDF confirmation required."
            )

            require(
                len(selections) == len(q["requirements"]),
                "Evidence count mismatch: " + qid
            )

            for req, selection in zip(
                q["requirements"], selections
            ):

                cid, start, end = selection

                matches = [
                    c for c in req["candidates"]
                    if c["chunk_id"] == cid
                ]

                require(
                    len(matches) == 1,
                    "Candidate not found: " + cid
                )

                candidate = matches[0]
                words = candidate["text"].split()

                require(
                    0 <= start < end <= len(words),
                    "Invalid offsets: " + cid
                )

                quote = " ".join(words[start:end])

                original = lookup[cid]

                require(
                    original["document_id"] == req["document_id"],
                    "Wrong source document: " + cid
                )

                require(
                    original["text"] == candidate["text"],
                    "Candidate text differs from source chunk"
                )

                span = stage.exact_span(original, quote)

                if q["split"] == "test":
                    if any(
                        stage.overlap(span, p)
                        for p in prior
                    ):
                        conflicts.append(
                            qid + ": overlap with previous smoke probe"
                        )

                evidence_spans.append(
                    (qid, q["split"], span)
                )

                decision["evidence"].append({
                    "chunk_id": cid,
                    "quote": quote,
                })

                sources.append({
                    "chunk_id": cid,
                    "page": candidate["page_number"],
                    "title": candidate["title"],
                    "url": candidate["source_url"],
                    "quote": quote,
                })

        decisions.append(decision)

        dashboard_records.append({
            "question": q,
            "decision": decision,
            "sources": sources,
        })

        print(
            qid,
            q["split"],
            decision["status"].upper()
        )

    # Check development/test evidence separation.

    for q1, split1, span1 in evidence_spans:

        if split1 != "dev":
            continue

        for q2, split2, span2 in evidence_spans:

            if split2 != "test":
                continue

            if stage.overlap(span1, span2):
                conflicts.append(
                    q1 + " / " + q2 + ": cross-split overlap"
                )

    if conflicts:

        print("\nEVIDENCE CONFLICTS")

        for conflict in sorted(set(conflicts)):
            print(conflict)

        raise RuntimeError(
            "Review requires adjustment before finalization"
        )

    review = {
        "run_id": draft["run_id"],
        "draft_sha256": digest,
        "reviewer": "AI-assisted candidate review; human confirmation pending",
        "decisions": decisions,
    }

    approved = {
        d["question_id"]
        for d in decisions
        if d["status"] == "approved"
    }

    split_counts = Counter(
        q["split"] for q in questions
        if q["question_id"] in approved
    )

    require(
        len(approved) >= 18
        and split_counts["dev"] >= 7
        and split_counts["test"] >= 10,
        "Insufficient approved questions"
    )

    for split in ("dev", "test"):

        categories = {
            q["category"]
            for q in questions
            if q["split"] == split
            and q["question_id"] in approved
        }

        require(
            categories == {
                "single_document",
                "multi_document",
                "unanswerable"
            },
            "Missing evaluation category"
        )

    summary = {
        "project": "DocuMind AI",
        "step": "18B",
        "reviewed_questions": len(decisions),
        "recommended_approved": len(approved),
        "recommended_rejected": len(decisions) - len(approved),
        "development_questions": split_counts["dev"],
        "heldout_test_questions": split_counts["test"],
        "evidence_spans_verified": len(evidence_spans),
        "draft_hash_verified": True,
        "source_text_verified": True,
        "previous_probe_overlap": False,
        "cross_split_overlap": False,
        "human_review_completed": False,
        "evaluation_executed": False,
        "status": "HUMAN_CONFIRMATION_REQUIRED",
    }

    save_json(
        RUN / "proposed_review.json",
        review
    )

    save_json(
        RUN / "review_recommendation_summary.json",
        summary
    )

    create_dashboard(dashboard_records, summary)

    return review, summary


def create_dashboard(records, summary):

    esc = html.escape

    page = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>DocuMind AI | Evaluation Review Results</title>
<style>
body {
    background: #101722;
    color: #e2e8f0;
    font: 16px Arial, sans-serif;
    max-width: 1100px;
    margin: auto;
    padding: 30px;
}
h1, h2, a { color: #38bdf8; }
article {
    background: #1e293b;
    padding: 22px;
    border-radius: 12px;
    margin-bottom: 20px;
}
pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: #111827;
    padding: 18px;
    border-radius: 8px;
}
.approved { color: #4ade80; }
.rejected { color: #f87171; }
small { color: #94a3b8; }
</style>
</head>
<body>

<h1>DOCUMIND AI | Evaluation Review</h1>

<p>
AI-assisted reference answers and source evidence.
Compare selected passages with original PDFs before
human confirmation. Not retrieval accuracy.
</p>
"""

    page += "<pre>" + esc(
        json.dumps(summary, indent=2)
    ) + "</pre>"

    for record in records:

        q = record["question"]
        d = record["decision"]

        page += "<article>"

        page += (
            "<h2>"
            + esc(q["question_id"])
            + " | "
            + esc(q["split"])
            + "</h2>"
        )

        page += (
            "<strong class='"
            + esc(d["status"])
            + "'>"
            + esc(d["status"].upper())
            + "</strong>"
        )

        page += "<h3>Question</h3>"
        page += "<p>" + esc(q["question"]) + "</p>"

        if d["reference_answer"]:

            page += "<h3>Reference answer</h3>"
            page += (
                "<p>"
                + esc(d["reference_answer"])
                + "</p>"
            )

        page += "<h3>Review notes</h3>"
        page += "<p>" + esc(d["notes"]) + "</p>"

        for source in record["sources"]:

            page += (
                "<h3>"
                + esc(source["title"])
                + " | PDF page "
                + str(source["page"])
                + "</h3>"
            )

            page += (
                "<small>"
                + esc(source["chunk_id"])
                + "</small>"
            )

            url = (
                source["url"].split("#")[0]
                + "#page="
                + str(source["page"])
            )

            page += (
                "<p><a target='_blank' "
                "rel='noopener noreferrer' href='"
                + esc(url, quote=True)
                + "'>Open original PDF page</a></p>"
            )

            page += (
                "<pre>"
                + esc(source["quote"])
                + "</pre>"
            )

        page += "</article>"

    page += "</body></html>"

    output = RUN / "reviewed_evaluation_dashboard.html"

    output.write_text(
        page,
        encoding="utf-8"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--confirm",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 18B - EVALUATION REVIEW")
    print("=" * 60)

    review, summary = prepare_review()

    print(json.dumps(summary, indent=2))

    if args.confirm:

        print("\nConfirm only after checking the selected PDF passages.")

        name = input("Reviewer name: ").strip()

        confirmation = input(
            "Type VERIFIED to confirm the actual human review: "
        ).strip()

        require(bool(name), "Reviewer name required")

        require(
            confirmation == "VERIFIED",
            "Human review not confirmed"
        )

        review["reviewer"] = (
            name + " (AI-assisted review, human confirmed)"
        )

        for decision in review["decisions"]:

            decision["notes"] = decision["notes"].replace(
                "Original PDF confirmation required.",
                "Original PDF reviewed by confirming reviewer."
            )

        save_json(
            RUN / "review_decisions.json",
            review
        )

        print("\nREVIEW DECISIONS SAVED")

    else:

        print("\nAI-ASSISTED REVIEW PREPARED")
        print("HUMAN CONFIRMATION PENDING")

    print("Outputs:", RUN)


if __name__ == "__main__":
    main()