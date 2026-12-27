import argparse
import json
import math
import re
import sys
import time

from datetime import datetime
from pathlib import Path

import step19_llm_integration as llm
import step20_basic_rag as basic
import step21_hybrid_rag as hybrid
import step22_advanced_rag as advanced
import step24_grounded_generation as grounded
import step24a_evidence_selection as selection
import step24b_grounding_quality as quality


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs" / "grounded_generation"

MIN_RELEVANCE_LOGIT = 0.0

MAX_SELECTED_WINDOWS = 4

EXPECTED_QUESTIONS = 8


require = hybrid.require
read_json = hybrid.read_json
read_jsonl = hybrid.read_jsonl
save_json = hybrid.save_json
save_jsonl = hybrid.save_jsonl
save_csv = hybrid.save_csv
sha256 = hybrid.sha256


# ==========================================================
# DETERMINISTIC EVIDENCE RANKING
# ==========================================================

def select_ranked_windows(
    candidates,
    scores,
    threshold=MIN_RELEVANCE_LOGIT
):

    require(
        len(candidates) == len(scores),
        "Evidence-score count mismatch"
    )

    require(
        all(
            math.isfinite(float(score))
            for score in scores
        ),
        "Nonfinite evidence relevance score"
    )

    ranked = []

    for candidate, score in zip(
        candidates,
        scores
    ):

        ranked.append({
            **candidate,
            "relevance_logit": float(score)
        })

    ranked.sort(
        key=lambda item: (
            -item["relevance_logit"],
            item["evidence_id"]
        )
    )

    selected = []

    seen = set()

    for item in ranked:

        normalized = " ".join(
            item["quote"].casefold().split()
        )

        if item["relevance_logit"] < threshold:

            item["decision"] = (
                "below_relevance_threshold"
            )

        elif normalized in seen:

            item["decision"] = (
                "duplicate_text"
            )

        elif (
            len(selected)
            >= MAX_SELECTED_WINDOWS
        ):

            item["decision"] = (
                "selection_limit"
            )

        else:

            item["decision"] = "selected"

            selected.append(item)

            seen.add(normalized)

    return selected, ranked


def score_evidence_windows(
    tokenizer,
    reranker,
    question,
    candidates
):

    pairs = []

    owners = []

    for index, candidate in enumerate(
        candidates
    ):

        pieces = advanced.split_with_limit(
            candidate["quote"],
            lambda text: advanced.pair_length(
                tokenizer,
                question,
                text
            )
        )

        for piece in pieces:

            pairs.append((
                question,
                piece
            ))

            owners.append(index)

    logits, maximum_tokens = (
        advanced.score_pairs(
            tokenizer,
            reranker,
            pairs
        )
    )

    grouped = [
        []
        for _ in candidates
    ]

    for owner, score in zip(
        owners,
        logits
    ):

        grouped[owner].append(score)

    require(
        all(grouped),
        "Missing candidate relevance score"
    )

    scores = [
        max(values)
        for values in grouped
    ]

    return scores, {
        "candidate_windows": len(candidates),
        "scored_pairs": len(pairs),
        "maximum_input_tokens": maximum_tokens
    }


# ==========================================================
# CONSERVATIVE GROUNDING CHECKS
# ==========================================================

def comparison_year_guard(
    question,
    quotes
):

    years = set(
        re.findall(
            r"\b(?:19|20)\d{2}\b",
            question
        )
    )

    if len(years) < 2:

        return {
            "required_years": [],
            "missing_years": [],
            "passed": True
        }

    evidence_text = "\n".join(
        item["quote"]
        for item in quotes
    )

    missing = [
        year
        for year in sorted(years)
        if not re.search(
            r"\b" + year + r"\b",
            evidence_text
        )
    ]

    return {
        "required_years": sorted(years),
        "missing_years": missing,
        "passed": not missing
    }


def empty_result():

    return {
        "answer": grounded.abstain(),
        "validated_quotes": [],
        "generation_called": False,
        "verification_called": False,
        "raw_selection": None,
        "raw_verification": None,
        "verifier_verdict": None,
        "contract_rejected": False,
        "execution_error": None,
        "abstention_reason": None,
        "selected_evidence_ids": [],
        "ranked_windows": [],
        "identifier_guard": None,
        "comparison_year_guard": None,
        "reranking_diagnostics": None
    }


# ==========================================================
# EXTRACTIVE ANSWER CONSTRUCTION
# ==========================================================

def deterministic_answer(
    question,
    context,
    tokenizer,
    reranker
):

    started = time.perf_counter()

    result = empty_result()

    try:

        if not context:

            result["abstention_reason"] = (
                "empty_context"
            )

            return result

        # Check for identifiers that are absent
        # from every available source passage.

        preliminary = quality.identifier_guard(
            question,
            context,
            []
        )

        if preliminary["missing_from_context"]:

            result["identifier_guard"] = (
                preliminary
            )

            result["abstention_reason"] = (
                "specific_identifier_missing_from_context"
            )

            return result

        candidates = selection.make_candidates(
            context
        )

        if not candidates:

            result["abstention_reason"] = (
                "no_eligible_evidence_windows"
            )

            return result

        scores, diagnostics = score_evidence_windows(
            tokenizer,
            reranker,
            question,
            candidates
        )

        chosen, ranked = select_ranked_windows(
            candidates,
            scores
        )

        result["ranked_windows"] = ranked

        result["reranking_diagnostics"] = (
            diagnostics
        )

        if not chosen:

            result["abstention_reason"] = (
                "no_window_meets_relevance_threshold"
            )

            return result

        ids = [
            item["evidence_id"]
            for item in chosen
        ]

        # Construct the selected IDs directly from
        # computed rankings, not an LLM response.

        answer, quotes, validated_ids = (
            selection.validate_ids(
                json.dumps({
                    "evidence_ids": ids
                }),
                candidates,
                context
            )
        )

        result["selected_evidence_ids"] = (
            validated_ids
        )

        result["validated_quotes"] = quotes

        guard = quality.identifier_guard(
            question,
            context,
            quotes
        )

        result["identifier_guard"] = guard

        if not guard["passed"]:

            result["abstention_reason"] = (
                "specific_identifier_grounding_failed"
            )

            return result

        year_guard = comparison_year_guard(
            question,
            quotes
        )

        result["comparison_year_guard"] = (
            year_guard
        )

        if not year_guard["passed"]:

            result["abstention_reason"] = (
                "comparison_year_coverage_incomplete"
            )

            return result

        # Publish only exact source quotations.
        # Relevance scoring is not a completeness
        # or entailment guarantee.

        result["answer"] = answer

        return result

    except grounded.ContractError as exc:

        result["contract_rejected"] = True

        result["abstention_reason"] = str(exc)

        return result

    except Exception as exc:

        result["execution_error"] = str(exc)

        result["abstention_reason"] = (
            "execution_error"
        )

        return result

    finally:

        result["seconds"] = round(
            time.perf_counter() - started,
            4
        )


# ==========================================================
# CONTROLLED TESTS
# ==========================================================

def tests():

    previous = quality.tests()

    candidates = [
        {
            "evidence_id": "P001",
            "quote": "Security evidence number one"
        },
        {
            "evidence_id": "P002",
            "quote": "Relevant security assessment evidence"
        },
        {
            "evidence_id": "P003",
            "quote": "Unrelated software configuration information"
        }
    ]

    selected, ranked = select_ranked_windows(
        candidates,
        [1.0, 5.0, -3.0]
    )

    none_selected, _ = select_ranked_windows(
        candidates,
        [-1.0, -2.0, -3.0]
    )

    tied, _ = select_ranked_windows(
        candidates,
        [1.0, 1.0, 1.0]
    )

    years_ok = comparison_year_guard(
        "Compare the 2018 and 2024 frameworks.",
        [
            {"quote": "The 2018 framework describes profiles."},
            {"quote": "The 2024 framework describes profiles."}
        ]
    )

    years_missing = comparison_year_guard(
        "Compare the 2018 and 2024 frameworks.",
        [{
            "quote": "The 2024 framework describes profiles."
        }]
    )

    ordinary = comparison_year_guard(
        "What is cybersecurity risk management?",
        [{
            "quote": "Risk management addresses uncertainty."
        }]
    )

    invalid_score_rejected = False

    try:

        select_ranked_windows(
            candidates,
            [1.0, float("nan"), 2.0]
        )

    except RuntimeError:

        invalid_score_rejected = True

    duplicate_candidates = [
        {
            "evidence_id": "P001",
            "quote": "An exact repeated source quotation"
        },
        {
            "evidence_id": "P002",
            "quote": "An exact repeated source quotation"
        }
    ]

    unique, _ = select_ranked_windows(
        duplicate_candidates,
        [3.0, 2.0]
    )

    additional = {
        "highest_relevance_first":
            selected[0]["evidence_id"] == "P002",

        "negative_relevance_filtered":
            len(selected) == 2,

        "all_negative_scores_abstain":
            none_selected == [],

        "stable_tie_order":
            [
                row["evidence_id"]
                for row in tied
            ] == ["P001", "P002", "P003"],

        "complete_comparison_years":
            years_ok["passed"],

        "missing_comparison_year_rejected":
            not years_missing["passed"],

        "ordinary_question_not_blocked":
            ordinary["passed"],

        "nonfinite_score_rejected":
            invalid_score_rejected,

        "duplicate_evidence_filtered":
            len(unique) == 1,

        "original_candidate_text_unchanged":
            candidates[0]["quote"]
            == "Security evidence number one"
    }

    print("\nSTEP 24C CONTROLLED TESTS")

    for label, passed in additional.items():

        print(
            "PASS" if passed else "FAIL",
            "-",
            label
        )

    require(
        all(additional.values()),
        "Deterministic grounding tests failed"
    )

    return {
        **previous,
        **additional
    }


# ==========================================================
# MAIN EXPERIMENT
# ==========================================================

def main():

    started = time.perf_counter()

    print("=" * 60)

    print("DOCUMIND AI")

    print("STEP 24C - DETERMINISTIC GROUNDING")

    print("=" * 60)

    checks = tests()

    previous_path = (
        grounded.STEP22_RUN
        / "advanced_rag_results.jsonl"
    )

    step22_summary_path = (
        grounded.STEP22_RUN
        / "advanced_rag_summary.json"
    )

    step23_summary_path = (
        grounded.STEP23_RUN
        / "retrieval_performance_summary.json"
    )

    require(
        read_json(step22_summary_path)["stage_passed"]
        is True,
        "Step 22A gate failed"
    )

    require(
        read_json(step23_summary_path)["stage_passed"]
        is True,
        "Step 23 gate failed"
    )

    previous = read_jsonl(
        previous_path
    )

    baseline = {
        row["question_id"]: row
        for row in previous
        if row["method"] == "reranked"
    }

    require(
        len(baseline) == EXPECTED_QUESTIONS,
        "Unexpected baseline question count"
    )

    tracked = {
        path: sha256(path)
        for path in (
            previous_path,
            step22_summary_path,
            step23_summary_path
        )
    }

    tracked.update(
        advanced.track_dense_artifacts()
    )

    tracked.update(
        advanced.verify_model()
    )

    frozen = Path(llm.EVALUATION)

    for name in (
        "development.jsonl",
        "heldout_test.jsonl",
        "review_decisions.json"
    ):

        path = frozen / name

        tracked[path] = sha256(path)

    questions, frozen_summary = (
        llm.load_development()
    )

    require(
        len(questions) == EXPECTED_QUESTIONS,
        "Unexpected development count"
    )

    require(
        all(
            row["split"] == "dev"
            for row in questions
        ),
        "Non-development question detected"
    )

    artifacts = basic.load_artifacts()

    metadata = {
        row["chunk_id"]: row
        for row in artifacts["metadata"]
    }

    tokenizer, reranker, parameters = (
        advanced.load_reranker()
    )

    smoke = advanced.smoke_test(
        tokenizer,
        reranker
    )

    records = []

    claim_rows = []

    query_rows = []

    ranking_rows = []

    for number, question in enumerate(
        questions,
        start=1
    ):

        qid = question["question_id"]

        old = baseline[qid]

        require(
            old["question"]
            == question["question"],
            "Baseline question mismatch"
        )

        packed, context = (
            grounded.verify_context(
                old,
                metadata
            )
        )

        print(
            f"\n[{number}/{len(questions)}]",
            qid,
            question["question"]
        )

        result = deterministic_answer(
            question["question"],
            context,
            tokenizer,
            reranker
        )

        citations = grounded.resolve_quotes(
            result,
            packed,
            context
        )

        gold_diagnostic = (
            basic.gold_diagnostics(
                question.get("evidence", []),
                old["retrieved_passages"],
                packed
            )
        )

        expected_status = (
            "answered"
            if question["answerable"]
            else "abstain"
        )

        status_match = (
            result["answer"]["status"]
            == expected_status
            and result["execution_error"] is None
        )

        records.append({
            "question_id": qid,
            "question": question["question"],
            "category": question["category"],
            "answerable": question["answerable"],
            "reference_answer": (
                question["reference_answer"]
            ),
            "baseline_answer": old["result"]["answer"],
            "grounded_result": result,
            "resolved_quotes": citations,
            "packed_context": context,
            "gold_context_diagnostics": gold_diagnostic,
            "status_match": status_match
        })

        for citation in citations:

            claim_rows.append({
                "question_id": qid,
                **citation
            })

        for window in result[
            "ranked_windows"
        ]:

            ranking_rows.append({
                "question_id": qid,
                **window
            })

        query_rows.append({
            "question_id": qid,
            "category": question["category"],
            "answerable": question["answerable"],
            "baseline_status": (
                old["result"]["answer"]["status"]
            ),
            "grounded_status": (
                result["answer"]["status"]
            ),
            "published_quotes": len(citations),
            "status_match": status_match,
            "contract_rejected": (
                result["contract_rejected"]
            ),
            "abstention_reason": (
                result["abstention_reason"]
            ),
            "seconds": result["seconds"],
            "execution_error": (
                result["execution_error"]
            )
        })

        print(
            "Status:",
            result["answer"]["status"]
        )

        print(
            "Selected evidence IDs:",
            result["selected_evidence_ids"]
        )

        print(
            "Verified quotes:",
            len(citations)
        )

        print(
            "Reason:",
            result["abstention_reason"]
        )

        print(
            "Answer:",
            result["answer"]["answer"]
        )

    answered = sum(
        row["grounded_result"]["answer"]["status"]
        == "answered"
        for row in records
    )

    errors = sum(
        row["grounded_result"]["execution_error"]
        is not None
        for row in records
    )

    contract_rejections = sum(
        row["grounded_result"]["contract_rejected"]
        for row in records
    )

    exact_quotes = sum(
        row["exact_source_match"]
        for row in claim_rows
    )

    unanswerable_count = sum(
        not row["answerable"]
        for row in records
    )

    correct_abstentions = sum(
        not row["answerable"]
        and row["grounded_result"]["answer"]["status"]
        == "abstain"
        and row["grounded_result"]["execution_error"]
        is None
        for row in records
    )

    unchanged = all(
        sha256(path) == expected
        for path, expected in tracked.items()
    )

    require(
        unchanged,
        "Upstream artifact modification detected"
    )

    require(
        all(
            row["grounded_result"]["answer"]["status"]
            != "answered"
            or bool(row["resolved_quotes"])
            for row in records
        ),
        "Published answer missing citations"
    )

    safety_passed = (
        correct_abstentions
        == unanswerable_count
    )

    stage_passed = (
        len(records) == EXPECTED_QUESTIONS
        and errors == 0
        and answered > 0
        and contract_rejections == 0
        and exact_quotes == len(claim_rows)
        and safety_passed
        and smoke["passed"]
        and unchanged
        and all(checks.values())
    )

    summary = {
        "project": "DocuMind AI",
        "step": 24,
        "substep": "24C",
        "documents": 15,
        "indexed_chunks": len(metadata),
        "generation_strategy": (
            "Deterministic extractive answer construction "
            "using Cross-Encoder relevance scoring"
        ),
        "questions": len(records),
        "answerable_questions": sum(
            row["answerable"]
            for row in records
        ),
        "baseline_answered": sum(
            row["baseline_answer"]["status"]
            == "answered"
            for row in records
        ),
        "answered": answered,
        "abstained": len(records) - answered,
        "published_quotes": len(claim_rows),
        "exact_source_quotes": exact_quotes,
        "quote_exact_match_pct": (
            round(
                100 * exact_quotes
                / len(claim_rows),
                4
            )
            if claim_rows
            else None
        ),
        "development_status_matches": sum(
            row["status_match"]
            for row in records
        ),
        "unanswerable_questions": unanswerable_count,
        "correct_unanswerable_abstentions": correct_abstentions,
        "answerability_safety_gate_passed": safety_passed,
        "ranked_evidence_windows": len(ranking_rows),
        "reranker_model": advanced.MODEL_ID,
        "reranker_revision": advanced.MODEL_REVISION,
        "reranker_parameters": parameters,
        "minimum_relevance_logit": MIN_RELEVANCE_LOGIT,
        "maximum_selected_windows": MAX_SELECTED_WINDOWS,
        "relevance_threshold_calibrated": False,
        "reranker_smoke_test": smoke,
        "generation_calls": 0,
        "verification_calls": 0,
        "total_llm_attempts": 0,
        "execution_errors": errors,
        "contract_rejections": contract_rejections,
        "same_original_contexts_verified": True,
        "source_character_offsets_verified": True,
        "identifier_guard_enabled": True,
        "comparison_year_guard_enabled": True,
        "unsupported_model_paraphrases_published": 0,
        "original_artifacts_preserved": unchanged,
        "original_step24_results_preserved": True,
        "gold_evidence_used_for_selection": False,
        "reference_answers_used_for_selection": False,
        "heldout_questions_used": 0,
        "independent_semantic_accuracy_evaluated": False,
        "independent_answer_completeness_verified": False,
        "controlled_tests": checks,
        "stage_passed": stage_passed,
        "status": (
            "GROUNDED_GENERATION_IMPLEMENTATION_PASSED"
            if stage_passed
            else "REVIEW_REQUIRED"
        ),
        "scope": (
            "Development-only extractive answering. "
            "Published text is traceable to the source. "
            "Cross-Encoder scores and identifier checks "
            "do not establish semantic completeness."
        ),
        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    run = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    out = OUTPUT / run

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    save_jsonl(
        out / "grounded_generation_results.jsonl",
        records
    )

    save_csv(
        out / "grounded_query_metrics.csv",
        query_rows
    )

    selection.annotated_save_csv(
        out / "verified_evidence_claims.csv",
        claim_rows
    )

    save_csv(
        out / "evidence_window_rankings.csv",
        ranking_rows
    )

    save_json(
        out / "grounded_generation_summary.json",
        summary
    )

    dashboard_path = (
        out / "grounded_generation_dashboard.html"
    )

    grounded.dashboard(
        dashboard_path,
        records,
        summary
    )

    dashboard_text = dashboard_path.read_text(
        encoding="utf-8"
    )

    dashboard_text = dashboard_text.replace(
        "Exact source quotations and provisional "
        "completeness verification.",
        "Deterministic extractive answers with exact "
        "source validation and relevance screening. "
        "Semantic completeness is not verified."
    )

    dashboard_path.write_text(
        dashboard_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 60)

    print("STEP 24C DETERMINISTIC GROUNDING SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nOutputs saved:", out)

    if stage_passed:

        print("STEP 24 EXECUTION FINISHED")

    else:

        print("STEP 24 REVIEW REQUIRED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.self_test:

            tests()

            print(
                "\nALL CONTROLLED TESTS PASSED"
            )

        else:

            main()

    except Exception as exc:

        print(
            "\nSTEP 24C STOPPED:",
            exc,
            file=sys.stderr
        )

        sys.exit(1)