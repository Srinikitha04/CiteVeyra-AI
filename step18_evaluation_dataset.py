import argparse
import json
import re
import sys
import unicodedata

from collections import Counter
from datetime import datetime
from pathlib import Path

import step14_text_embeddings as s14


s13 = s14.step13
require = s14.require

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "outputs/evaluation_dataset"

RUN17 = (
    ROOT
    / "outputs/bm25_keyword_search"
    / "run_20261225_152800_087743"
)


# ============================================================
# SINGLE-DOCUMENT QUESTIONS
# ============================================================

SINGLE = [

    (
        "dev",
        "DOC001",
        "What distinction does the AI RMF make between measuring risk and determining acceptable risk?",
        ["risk measurement", "risk tolerance"]
    ),

    (
        "test",
        "DOC002",
        "What is meant by confabulation in the Generative AI Profile?",
        ["confabulation", "false", "erroneous"]
    ),

    (
        "dev",
        "DOC003",
        "What purpose do the implementation tiers serve in the 2018 Cybersecurity Framework?",
        ["implementation tiers", "risk management"]
    ),

    (
        "test",
        "DOC004",
        "How does the GOVERN function contribute to cybersecurity risk management?",
        ["govern", "strategy", "policy"]
    ),

    (
        "test",
        "DOC005",
        "Why does an organization conduct a risk assessment?",
        ["risk assessment", "decision", "risk"]
    ),

    (
        "dev",
        "DOC006",
        "What is the purpose of the Prepare step in the Risk Management Framework?",
        ["prepare", "risk management framework", "organization"]
    ),

    (
        "test",
        "DOC007",
        "What organizational levels are used to view information security risk?",
        ["tier 1", "tier 2", "tier 3"]
    ),

    (
        "test",
        "DOC008",
        "What does the least privilege control require for authorized access?",
        ["ac-6", "least privilege", "authorized"]
    ),

    (
        "test",
        "DOC009",
        "Which methods can assess whether a security control has been implemented effectively?",
        ["examine", "interview", "test"]
    ),

    (
        "dev",
        "DOC010",
        "How can lessons learned from incident response improve future incident handling?",
        ["lessons learned", "improvement", "incident"]
    ),

    (
        "test",
        "DOC011",
        "Why is network location alone insufficient to establish trust in a zero trust architecture?",
        ["implicit trust", "network location", "zero trust"]
    ),

    (
        "dev",
        "DOC012",
        "How does the SSDF organize its secure software development practices?",
        [
            "prepare the organization",
            "protect the software",
            "produce well-secured software"
        ]
    ),

    (
        "test",
        "DOC013",
        "What is the role of assurance in engineering trustworthy secure systems?",
        ["assurance", "trustworthy", "engineering"]
    ),

    (
        "dev",
        "DOC014",
        "What distinct functions do identity proofing, authentication, and federation serve?",
        ["identity proofing", "authentication", "federation"]
    ),

    (
        "test",
        "DOC015",
        "How does a cybersecurity risk register support enterprise risk management?",
        ["risk register", "enterprise risk management"]
    )

]


# ============================================================
# MULTI-DOCUMENT QUESTIONS
# ============================================================

MULTI = [

    (
        "dev",
        "How do the 2018 and 2024 Cybersecurity Frameworks describe the purpose of organizational profiles?",
        [
            ("DOC003", ["profile", "current", "target"]),
            ("DOC004", ["organizational profile", "current", "target"])
        ]
    ),

    (
        "dev",
        "How does a control catalog differ from a control assessment procedure?",
        [
            ("DOC008", ["controls", "catalog"]),
            ("DOC009", ["assessment procedures", "assessment objectives"])
        ]
    ),

    (
        "test",
        "How does the Generative AI Profile relate to the broader AI Risk Management Framework?",
        [
            ("DOC001", ["profiles", "use cases"]),
            ("DOC002", ["profile", "ai rmf"])
        ]
    ),

    (
        "test",
        "How can information from a security risk assessment inform enterprise-level cybersecurity risk reporting?",
        [
            ("DOC005", ["communicate", "risk assessment results"]),
            ("DOC015", ["risk register", "enterprise"])
        ]
    ),

    (
        "test",
        "What does Zero Trust say about access decisions, and what does the SSDF say about protecting software?",
        [
            ("DOC011", ["access", "dynamic policy", "resources"]),
            ("DOC012", ["protect the software", "unauthorized", "tampering"])
        ]
    )

]


# ============================================================
# UNANSWERABLE QUESTIONS
# ============================================================

NEGATIVE = [

    (
        "dev",
        "What was the exact 2026 cybersecurity training expenditure of the fictional Alder-73 Corporation?"
    ),

    (
        "dev",
        "What is the private incident ticket identifier for the fictional Meridian-82 company's first breach?"
    ),

    (
        "test",
        "What is the personal mobile number of the fictional Orion-94 organization's security director?"
    ),

    (
        "test",
        "What was the exact number of security engineers employed by the fictional Cedar-61 company on 1 June 2026?"
    )

]


# ============================================================
# UTILITIES
# ============================================================

def sha(path):

    return s13.file_hash(path)


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=True,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def write_jsonl(path, rows):

    s14.save_jsonl(
        path,
        rows
    )


def norm(text):

    text = unicodedata.normalize(
        "NFKC",
        text
    ).casefold()

    return " ".join(
        re.findall(
            r"[^\W_]+",
            text
        )
    )


# ============================================================
# QUESTION DEFINITIONS
# ============================================================

def specs():

    result = []

    def add(split, kind, question, requirements):

        result.append(
            dict(
                question_id=f"E{len(result) + 1:03}",
                split=split,
                category=kind,
                question=question,
                requirements=[
                    dict(
                        document_id=d,
                        anchors=a
                    )
                    for d, a in requirements
                ]
            )
        )

    for split, d, q, a in SINGLE:

        add(
            split,
            "single_document",
            q,
            [(d, a)]
        )

    for split, q, req in MULTI:

        add(
            split,
            "multi_document",
            q,
            req
        )

    for split, q in NEGATIVE:

        add(
            split,
            "unanswerable",
            q,
            []
        )

    require(
        len(result) == 24

        and len({
            norm(q["question"])
            for q in result
        }) == 24,

        "Question definition mismatch"
    )

    require(
        Counter(
            q["split"]
            for q in result
        ) == {
            "dev": 10,
            "test": 14
        },

        "Split count mismatch"
    )

    return result


# ============================================================
# FIND CANDIDATE EVIDENCE
# ============================================================

def candidate_chunks(rows, req, limit=5):

    matches = []

    for c in rows:

        if c["document_id"] != req["document_id"]:

            continue

        text = " " + norm(c["text"]) + " "

        score = sum(
            (" " + norm(a) + " ") in text
            for a in req["anchors"]
        )

        if score:

            matches.append(
                (score, c)
            )

    matches.sort(
        key=lambda x: (
            -x[0],
            -x[1]["word_count"],
            x[1]["chunk_id"]
        )
    )

    seen = set()

    result = []

    for score, c in matches:

        if c["run_id"] in seen:

            continue

        seen.add(
            c["run_id"]
        )

        result.append(
            dict(
                anchor_matches=score,
                chunk_id=c["chunk_id"],
                title=c["title"],
                page_number=c["page_number"],
                page_id=c["page_id"],
                source_url=c["source_url"],
                text=c["text"]
            )
        )

        if len(result) == limit:

            break

    return result


# ============================================================
# EXACT SOURCE-SPAN VERIFICATION
# ============================================================

def exact_span(c, quote):

    words = c["text"].split()

    target = quote.split()

    require(
        5 <= len(target) <= 120,

        "Evidence quote must have 5-120 exact words"
    )

    matches = [

        i

        for i in range(
            len(words) - len(target) + 1
        )

        if words[i:i + len(target)] == target

    ]

    require(
        len(matches) == 1,

        "Quote absent or ambiguous; copy exact unique text"
    )

    start = (
        c["run_word_start"]
        + matches[0]
    )

    return dict(
        document_id=c["document_id"],
        page_id=c["page_id"],
        page_number=c["page_number"],
        title=c["title"],
        source_url=c["source_url"],
        source_sha256=c["source_sha256"],
        run_id=c["run_id"],
        run_word_start=start,

        run_word_end_exclusive=(
            start + len(target)
        ),

        anchor_chunk_id=c["chunk_id"],

        quote=" ".join(target)
    )


def overlap(a, b):

    return (

        a["run_id"] == b["run_id"]

        and max(
            a["run_word_start"],
            b["run_word_start"]
        )

        < min(
            a["run_word_end_exclusive"],
            b["run_word_end_exclusive"]
        )

    )


# ============================================================
# CONTROLLED TESTS
# ============================================================

def tests():

    c = dict(
        text="one two three four five six seven eight",
        run_word_start=40,
        document_id="DOC001",
        page_id="P1",
        page_number=1,
        title="sample",
        source_url="https://example.org",
        source_sha256="synthetic",
        run_id="R1",
        chunk_id="C1",
        word_count=8
    )

    a = exact_span(
        c,
        "two three four five six"
    )

    rejected = False

    try:

        exact_span(
            c,
            "one two invented four five"
        )

    except RuntimeError:

        rejected = True

    checks = dict(

        question_count=(
            len(specs()) == 24
        ),

        split_counts=(
            Counter(
                q["split"]
                for q in specs()
            ) == {
                "dev": 10,
                "test": 14
            }
        ),

        unique_questions=(
            len({
                norm(q["question"])
                for q in specs()
            }) == 24
        ),

        source_offset=(
            a["run_word_start"] == 41

            and a["run_word_end_exclusive"] == 46
        ),

        fabricated_quote_rejected=rejected,

        matching_anchors=(
            len(
                candidate_chunks(
                    [c],
                    dict(
                        document_id="DOC001",
                        anchors=["two three"]
                    )
                )
            ) == 1
        ),

        wrong_document_rejected=(
            not candidate_chunks(
                [c],
                dict(
                    document_id="DOC002",
                    anchors=["two three"]
                )
            )
        ),

        overlap_detected=overlap(
            a,
            dict(
                a,
                run_word_start=45,
                run_word_end_exclusive=49
            )
        ),

        adjacent_not_overlap=not overlap(
            a,
            dict(
                a,
                run_word_start=46,
                run_word_end_exclusive=49
            )
        )

    )

    for name, value in checks.items():

        print(
            ("PASS" if value else "FAIL")
            + " - "
            + name
        )

    require(
        all(checks.values()),
        "Controlled tests failed"
    )

    return checks


# ============================================================
# VERIFY STEP 17 AND CORPUS
# ============================================================

def upstream():

    summary = read_json(
        RUN17 / "bm25_summary.json"
    )

    require(

        summary["stage_passed"] is True

        and summary["persistence_verified"] is True

        and summary["faiss_reference_reverified"] is True

        and summary["indexes"] == 3,

        "Step 17 gate failed"

    )

    manifest = ROOT / summary["index_manifest"]

    require(
        sha(manifest)
        == summary["index_manifest_sha256"],

        "BM25 manifest mismatch"
    )

    entries = read_json(manifest)["indexes"]

    require(
        {
            x["strategy"]
            for x in entries
        } == set(s13.FILES),

        "BM25 strategy mismatch"
    )

    for e in entries:

        for name in (
            "metadata",
            "vocabulary",
            "postings"
        ):

            require(

                sha(
                    ROOT / e[name + "_path"]
                ) == e[name + "_sha256"],

                "BM25 artifact mismatch: " + name

            )

    rows, report = s14.load_chunks()

    require(

        sum(map(len, rows.values()))

        == summary["total_indexed_chunks"],

        "Corpus row count mismatch"

    )

    return rows, report


# ============================================================
# INTERACTIVE EVALUATION REVIEW DASHBOARD
# ============================================================

def dashboard(out, draft, digest):

    data = json.dumps(

        dict(
            run_id=draft["run_id"],
            draft_sha256=digest,
            questions=draft["questions"]
        ),

        ensure_ascii=True

    ).replace("<", "\\u003c")

    page = """

<!doctype html>

<html>

<head>

<meta charset="utf-8">

<title>DocuMind AI | Evaluation Review</title>

<style>

body {
    background: #121824;
    color: #e5eef8;
    font: 15px system-ui;
    max-width: 1100px;
    margin: auto;
    padding: 24px;
}

h1, h2, a {
    color: #62cfe9;
}

article, fieldset {
    background: #202b3b;
    padding: 16px;
    margin: 12px 0;
    border: 1px solid #425467;
    border-radius: 8px;
}

textarea, input, select, button {
    font: inherit;
    color: #e5eef8;
    background: #151e2c;
    border: 1px solid #53677e;
    padding: 8px;
}

textarea {
    width: 95%;
    min-height: 80px;
}

input {
    width: 90%;
}

select {
    max-width: 95%;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

button {
    cursor: pointer;
    background: #145f63;
}

label {
    display: block;
    margin: 8px 0;
}

.toolbar {
    position: sticky;
    top: 0;
    background: #121824;
    padding: 12px;
    z-index: 1;
}

</style>

</head>

<body>

<h1>DOCUMIND AI | Evaluation Dataset Review</h1>

<p>

Verify each source against the original PDF.
Anchor matches are suggestions, not proof.

Select evidence, copy 5–120 exact words from the
displayed chunk, and write the answer in your own words.

For unanswerable items, confirm that the requested
fictional fact cannot be established from this corpus.

Reject unsupported items rather than guessing.

Do not tune retrieval using test questions.

</p>

<div class="toolbar">

<label>
Reviewer identifier

<input id="reviewer"
placeholder="Your name or reviewer ID">

</label>

<button id="save">
Download review_decisions.json
</button>

<span id="count"></span>

</div>

<div id="questions"></div>

<script>

const draft =
""" + data + """;

const root = document.getElementById('questions');

const forms = [];

function node(tag, text, parent) {

    const e = document.createElement(tag);

    if (text !== null) {

        e.textContent = text;

    }

    if (parent) {

        parent.append(e);

    }

    return e;

}

function field(parent, label, tag) {

    node('label', label, parent);

    return node(tag, null, parent);

}

for (const q of draft.questions) {

    const a = node('article', null, root);

    node(
        'h2',
        q.question_id
        + ' | '
        + q.split
        + ' | '
        + q.category,
        a
    );

    node('p', q.question, a);

    const answer = field(
        a,
        'Reference answer (own words)',
        'textarea'
    );

    const evidence = [];

    for (const req of q.requirements) {

        const box = node(
            'fieldset',
            null,
            a
        );

        node(
            'legend',
            req.document_id,
            box
        );

        const sel = field(
            box,
            'Evidence candidate',
            'select'
        );

        const blank = node(
            'option',
            'Select a candidate or enter a chunk ID',
            sel
        );

        blank.value = '';

        for (const c of req.candidates) {

            const o = node(
                'option',
                c.chunk_id
                + ' | PDF page '
                + c.page_number
                + ' | anchors '
                + c.anchor_matches,
                sel
            );

            o.value = c.chunk_id;

        }

        const id = field(
            box,
            'Selected chunk ID (manual override allowed)',
            'input'
        );

        const show = node(
            'pre',
            'Select a candidate to show extracted text.',
            box
        );

        const link = node(
            'a',
            '',
            box
        );

        link.target = '_blank';

        link.rel = 'noopener noreferrer';

        const quote = field(
            box,
            'Exact supporting quote (5–120 words)',
            'textarea'
        );

        sel.onchange = () => {

            const c = req.candidates.find(
                x => x.chunk_id === sel.value
            );

            id.value = c ? c.chunk_id : '';

            show.textContent =
                c ? c.text : 'No candidate selected';

            link.textContent =
                c ? 'Open original PDF, page '
                + c.page_number : '';

            if (c) {

                link.href =
                    c.source_url
                    + '#page='
                    + c.page_number;

            } else {

                link.removeAttribute('href');

            }

        };

        evidence.push({
            id,
            quote
        });

    }

    const notes = field(
        a,
        'Review notes / reason for rejection or unanswerability',
        'textarea'
    );

    const decision = field(
        a,
        'Decision',
        'select'
    );

    for (
        const v of [
            'pending',
            'approved',
            'rejected'
        ]
    ) {

        const o = node(
            'option',
            v,
            decision
        );

        o.value = v;

    }

    forms.push({
        q,
        answer,
        evidence,
        notes,
        decision
    });

    decision.onchange = () => {

        document.getElementById('count').textContent =

            forms.filter(
                f => f.decision.value !== 'pending'
            ).length

            + '/'

            + forms.length

            + ' reviewed';

    };

}

document.getElementById('save').onclick = () => {

    const review = {

        run_id: draft.run_id,

        draft_sha256: draft.draft_sha256,

        reviewer: document.getElementById(
            'reviewer'
        ).value.trim(),

        decisions: forms.map(
            f => ({

                question_id: f.q.question_id,

                status: f.decision.value,

                reference_answer:
                    f.answer.value.trim(),

                notes:
                    f.notes.value.trim(),

                evidence: f.evidence.map(
                    e => ({

                        chunk_id:
                            e.id.value.trim(),

                        quote:
                            e.quote.value.trim()

                    })
                )

            })
        )

    };

    const url = URL.createObjectURL(

        new Blob(

            [JSON.stringify(review, null, 2)],

            {type: 'application/json'}

        )

    );

    const a = document.createElement('a');

    a.href = url;

    a.download = 'review_decisions.json';

    a.click();

    setTimeout(
        () => URL.revokeObjectURL(url),
        1000
    );

};

</script>

</body>

</html>

"""

    (
        out / "evaluation_review_dashboard.html"
    ).write_text(
        page,
        encoding="utf-8"
    )


# ============================================================
# PREPARE DRAFT DATASET
# ============================================================

def prepare():

    print("=" * 60)
    print("DOCUMIND AI")
    print("STEP 18 - EVALUATION DATASET PREPARATION")
    print("=" * 60)

    checks = tests()

    print("\nVerifying Step 17 and corpus artifacts...")

    rows, report = upstream()

    questions = specs()

    fixed = rows["fixed_words"]

    print("\nFinding candidate evidence...")

    for q in questions:

        for req in q["requirements"]:

            req["candidates"] = candidate_chunks(
                fixed,
                req
            )

        print(
            q["question_id"],
            q["split"],
            q["category"]
        )

    run = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    out = OUT / run

    out.mkdir(parents=True)

    draft = dict(

        project="DocuMind AI",

        step=18,

        run_id=run,

        questions=questions,

        corpus_hashes={
            s: sha(p)
            for s, p in s13.FILES.items()
        }

    )

    path = out / "evaluation_draft.json"

    write_json(
        path,
        draft
    )

    dashboard(
        out,
        draft,
        sha(path)
    )

    missing = [

        dict(
            question_id=q["question_id"],
            document_id=r["document_id"]
        )

        for q in questions

        for r in q["requirements"]

        if not r["candidates"]

    ]

    summary = dict(

        step=18,

        documents=report["documents"],

        draft_questions=len(questions),

        development=10,

        held_out_test=14,

        requirements_without_candidates=missing,

        controlled_tests=checks,

        review_pending=True,

        stage_passed=False,

        status="REVIEW_REQUIRED",

        draft_sha256=sha(path)

    )

    write_json(
        out / "evaluation_draft_summary.json",
        summary
    )

    print("\n" + "=" * 60)

    print("STEP 18 DRAFT SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("Review outputs:", out)

    print(
        "STEP 18 DRAFT PREPARED - REVIEW REQUIRED"
    )


# ============================================================
# FINALIZE HUMAN-REVIEWED DATASET
# ============================================================

def finalize(review_path):

    review = read_json(review_path)

    run = review["run_id"]

    require(
        re.fullmatch(
            r"run_\d{8}_\d{6}_\d{6}",
            run
        ),
        "Invalid run identifier"
    )

    out = OUT / run

    path = out / "evaluation_draft.json"

    require(
        sha(path) == review["draft_sha256"],
        "Draft hash mismatch"
    )

    draft = read_json(path)

    require(
        bool(review["reviewer"].strip()),
        "Reviewer identifier required"
    )

    rows, _ = upstream()

    require(

        draft["corpus_hashes"] == {
            s: sha(p)
            for s, p in s13.FILES.items()
        },

        "Corpus changed since draft"

    )

    lookup = {
        c["chunk_id"]: c
        for c in rows["fixed_words"]
    }

    decisions = {
        d["question_id"]: d
        for d in review["decisions"]
    }

    require(

        len(decisions)

        == len(review["decisions"])

        == len(draft["questions"])

        and set(decisions) == {
            q["question_id"]
            for q in draft["questions"]
        },

        "Incomplete or duplicate review decisions"

    )

    approved = []

    rejected = []

    probes = s14.make_probes(
        rows["fixed_words"]
    )

    prior = [

        dict(
            run_id=p["expected_run_id"],
            run_word_start=p["expected_start"],
            run_word_end_exclusive=p["expected_end"]
        )

        for p in probes

    ]

    for q in draft["questions"]:

        d = decisions[q["question_id"]]

        label = q["question_id"]

        require(
            d["status"] in ("approved", "rejected"),
            label + ": review pending"
        )

        if d["status"] == "rejected":

            require(
                bool(d["notes"].strip()),
                label + ": rejection reason required"
            )

            rejected.append(
                dict(
                    question_id=label,
                    reason=d["notes"]
                )
            )

            continue

        answer = d["reference_answer"].strip()

        require(
            bool(answer),
            label + ": reference answer required"
        )

        require(
            len(d["evidence"]) == len(q["requirements"]),
            label + ": evidence count mismatch"
        )

        evidence = []

        for req, ev in zip(
            q["requirements"],
            d["evidence"]
        ):

            c = lookup.get(
                ev["chunk_id"]
            )

            require(

                c is not None

                and c["document_id"] == req["document_id"],

                label + ": incorrect evidence chunk/document"

            )

            try:

                span = exact_span(
                    c,
                    ev["quote"]
                )

            except RuntimeError as exc:

                raise RuntimeError(
                    label + ": " + str(exc)
                ) from exc

            if q["split"] == "test":

                require(

                    not any(
                        overlap(span, p)
                        for p in prior
                    ),

                    label
                    + ": test evidence overlaps earlier copied-source probe"

                )

            evidence.append(span)

        if q["category"] == "unanswerable":

            require(
                bool(d["notes"].strip()),
                label + ": unanswerability rationale required"
            )

        approved.append(

            dict(

                question_id=label,

                split=q["split"],

                category=q["category"],

                question=q["question"],

                reference_answer=answer,

                answerable=(
                    q["category"] != "unanswerable"
                ),

                evidence=evidence,

                review_notes=d["notes"]

            )

        )

    dev = [
        r
        for r in approved
        if r["split"] == "dev"
    ]

    test = [
        r
        for r in approved
        if r["split"] == "test"
    ]

    for a in dev:

        for b in test:

            require(

                not any(
                    overlap(x, y)
                    for x in a["evidence"]
                    for y in b["evidence"]
                ),

                a["question_id"]

                + " and "

                + b["question_id"]

                + ": cross-split evidence overlap"

            )

    require(

        len(approved) >= 18

        and len(dev) >= 7

        and len(test) >= 10,

        "Too few approved evaluation questions"

    )

    for split in (dev, test):

        require(

            {
                r["category"]
                for r in split
            }

            == {
                "single_document",
                "multi_document",
                "unanswerable"
            },

            "A split lacks a question category"

        )

    frozen = out / datetime.now().strftime(
        "frozen_%Y%m%d_%H%M%S_%f"
    )

    frozen.mkdir()

    for name, records in [

        ("development", dev),

        ("heldout_test", test),

        ("rejected", rejected)

    ]:

        write_jsonl(
            frozen / (name + ".jsonl"),
            records
        )

    write_json(
        frozen / "review_decisions.json",
        review
    )

    summary = dict(

        project="DocuMind AI",

        step=18,

        stage_passed=True,

        status="FROZEN_REVIEWED_PILOT",

        development_questions=len(dev),

        heldout_test_questions=len(test),

        rejected_questions=len(rejected),

        category_counts=dict(
            Counter(
                r["category"]
                for r in approved
            )
        ),

        reviewer=review["reviewer"],

        draft_sha256=sha(path),

        corpus_hashes=draft["corpus_hashes"],

        files={
            p.name: sha(p)
            for p in frozen.iterdir()
            if p.is_file()
        },

        source_spans_verified=True,

        semantic_review_attested=True,

        evaluation_executed=False,

        scope=(
            "Small human-reviewed pilot; "
            "test set not used for tuning. "
            "Review attestation is not automated semantic proof."
        )

    )

    write_json(
        frozen / "evaluation_summary.json",
        summary
    )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("Frozen dataset:", frozen)

    print("STEP 18 EXECUTION FINISHED")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--self-test",
        action="store_true"
    )

    group.add_argument(
        "--finalize",
        type=Path
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            tests()

            print("\nALL CONTROLLED TESTS PASSED")

        elif args.finalize:

            finalize(args.finalize)

        else:

            prepare()

    except Exception as exc:

        print(
            "STEP 18 STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)