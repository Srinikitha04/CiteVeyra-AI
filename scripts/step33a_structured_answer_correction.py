import json

import step33_structured_answer_generation as original


def corrected_generate_answer(

    turn,

    sources,

    attempts,

    case_id

):

    evidence = [

        {

            "source_id": s["source_id"],

            "title": s["title"],

            "pdf_page": s["pdf_page"],

            "excerpt": s["quote"],

        }

        for s in sources

    ]

    schema = {

        "type": "object",

        "properties": {

            "points": {

                "type": "array",

                "maxItems": 3,

                "items": {

                    "type": "object",

                    "properties": {

                        "claim": {

                            "type": "string"

                        },

                        "source_id": {

                            "type": "string",

                            "enum": [

                                s["source_id"]

                                for s in sources

                            ]

                        }

                    },

                    "required": [

                        "claim",

                        "source_id"

                    ],

                    "additionalProperties": False

                }

            },

            "limitations": {

                "type": "string"

            }

        },

        "required": [

            "points",

            "limitations"

        ],

        "additionalProperties": False

    }

    prompt = (

        "Identify facts in the supplied excerpts that directly "

        "answer the user's question.\n"

        "A complete explanation is not required.\n"

        "A useful partial answer is acceptable when its claims "

        "are directly supported by the evidence.\n"

        "For each supported fact, write one concise claim and "

        "identify its source_id.\n"

        "Do not reject relevant evidence simply because "

        "some details are missing.\n"

        "Use the limitations field to identify missing details.\n"

        "Do not invent information.\n"

        "Do not use merely a document title or date as an "

        "explanation of a substantive concept.\n"

        "If there are no directly relevant supported facts, "

        "return an empty points array.\n"

        "Return exactly the requested JSON fields.\n"

        "Each claim must contain no more than 60 words.\n"

        "Maximum three claims.\n"

        "Do not place source markers inside claim strings.\n\n"

        "Current question:\n"

        + turn["question"]

        + "\n\nRemembered topic:\n"

        + turn["remembered_topic"]

        + "\n\nEvidence:\n"

        + json.dumps(

            evidence,

            ensure_ascii=False

        )

    )

    last_valid_abstention = None

    for attempt in range(1, 4):

        log = {

            "case_id": case_id,

            "attempt": attempt,

            "correction": "partial_answer_policy",

        }

        try:

            response = original.request_json(

                "/api/chat",

                {

                    "model": original.LLM_MODEL,

                    "stream": False,

                    "format": schema,

                    "messages": [

                        {

                            "role": "system",

                            "content": (

                                "Extract useful question-relevant "

                                "facts only from the provided "

                                "evidence. Partial coverage is "

                                "acceptable when limitations are "

                                "explicit. Never fabricate claims "

                                "or citations."

                            )

                        },

                        {

                            "role": "user",

                            "content": prompt

                        }

                    ],

                    "options": {

                        "temperature": 0,

                        "num_ctx": 8192,

                        "num_predict": 512,

                    }

                },

                timeout=180

            )

            raw_text = response["message"]["content"]

            log["raw_response"] = raw_text

            original.require(

                response.get("done_reason") != "length",

                "Generation limit reached"

            )

            raw = json.loads(raw_text)

            original.require(

                isinstance(raw, dict)

                and set(raw) == {

                    "points",

                    "limitations"

                },

                "Invalid corrected response fields"

            )

            original.require(

                isinstance(raw["points"], list),

                "Points must be an array"

            )

            # Status is derived from actual returned claims.
            # No claims or source identifiers are fabricated.

            structured = {

                "status": (

                    "answered"

                    if raw["points"]

                    else "abstain"

                ),

                "points": raw["points"],

                "limitations": raw["limitations"],

            }

            # Preserve the original strict validator.

            validated = original.validate_answer(

                structured,

                sources

            )

            result = {

                **validated,

                "contract_valid": True,

            }

            log["accepted"] = True

            log["status"] = result["status"]

            attempts.append(log)

            if result["status"] == "answered":

                return result

            last_valid_abstention = result

            print(

                "Valid abstention:",

                result["limitations"]

            )

            # Reconsider evidence once, without requiring
            # the model to manufacture an answer.

            if attempt >= 2:

                return result

            prompt += (

                "\nReview the excerpts again for any direct "

                "answer fragment. If such a fragment exists, "

                "return it as a limited claim. Otherwise "

                "retain an empty points array."

            )

        except Exception as exc:

            log["accepted"] = False

            log["error"] = str(exc)

            attempts.append(log)

            print(

                "Retry",

                attempt,

                "|",

                exc

            )

            prompt += (

                "\nUse only the required JSON fields "

                "and available source identifiers."

            )

    if last_valid_abstention is not None:

        return last_valid_abstention

    return {

        "status": "abstain",

        "points": [],

        "limitations": (

            "No valid structured response obtained. "

            "Manual review required."

        ),

        "contract_valid": False,

    }


def correction_tests():

    sources = [

        {"source_id": "S1"}

    ]

    partial = {

        "status": "answered",

        "points": [

            {

                "claim": "A limited evidence-supported claim.",

                "source_id": "S1"

            }

        ],

        "limitations": (

            "Some requested details are unavailable."

        ),

    }

    result = original.validate_answer(

        partial,

        sources

    )

    assert result["status"] == "answered"

    print("PASS - supported_partial_answer_allowed")

    abstain = {

        "status": "abstain",

        "points": [],

        "limitations": "No relevant facts available.",

    }

    assert original.validate_answer(

        abstain,

        sources

    )["status"] == "abstain"

    print("PASS - safe_abstention_preserved")

    invalid = {

        **partial,

        "points": [

            {

                "claim": "Unsupported citation.",

                "source_id": "S99"

            }

        ]

    }

    try:

        original.validate_answer(

            invalid,

            sources

        )

    except ValueError:

        print("PASS - fabricated_citation_rejected")

    else:

        raise AssertionError(

            "Invalid citation accepted"

        )


def main():

    print("=" * 60)

    print("CITEVEYRA AI")

    print("STEP 33A - PARTIAL ANSWER CORRECTION")

    print("=" * 60)

    correction_tests()

    original_save_json = original.save_json

    def save_with_provenance(path, data):

        if path.name == "structured_answer_summary.json":

            data["substep"] = "33A"

            data["partial_answer_policy"] = True

            data["original_validator_retained"] = True

            data["previous_results_overwritten"] = False

            data["additional_controlled_tests"] = 3

            data["semantic_correctness_verified"] = False

        original_save_json(

            path,

            data

        )

    original.generate_answer = corrected_generate_answer

    original.save_json = save_with_provenance

    # Use the original pipeline to verify all artifacts,
    # generate answers and create a separate timestamped run.

    original.main()


if __name__ == "__main__":

    main()