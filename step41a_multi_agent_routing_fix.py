
import step41_multi_agent_collaboration as base

from step38a_research_routing_fix import (
    CorrectedResearchRouter,
)


class IntegratedResearchRouter(
    CorrectedResearchRouter
):

    def classify(self, session_id, question):

        decision = super().classify(
            session_id,
            question,
        )

        if (
            decision["route"] == "clarification"
            and decision["reason"]
            == "Unresolved conversational reference"
        ):

            document_id = self.resolve_document(
                question
            )

            # An explicitly named, recognized document
            # resolves the conversational reference.
            if document_id:

                return self.decision(
                    "document_search",
                    "Explicit document resolves "
                    "the reference within the question",
                    query=question,
                )

        return decision


def main():

    print("=" * 60)
    print("CITEVEYRA AI")
    print("STEP 41A - MULTI-AGENT ROUTING CORRECTION")
    print("=" * 60)

    router = IntegratedResearchRouter({
        "DOC004":
            "Cybersecurity Framework Version 2.0",

        "DOC011":
            "Zero Trust Architecture",

        "DOC012":
            "Secure Software Development Framework",
    })

    expected_routes = {
        "MA001": "document_search",
        "MA002": "document_search",
        "MA003": "document_search",
        "MA004": "clarification",
    }

    print("\nVERIFYING ALL DEMONSTRATION ROUTES")

    for case_id, session_id, question in (
        base.demonstration_cases()
    ):

        decision = router.classify(
            session_id,
            question,
        )

        observed = decision["route"]

        expected = expected_routes[case_id]

        print(
            f"{case_id} | "
            f"Expected: {expected} | "
            f"Observed: {observed}"
        )

        if observed != expected:

            raise RuntimeError(
                f"Routing mismatch for {case_id}"
            )

    tests = {

        "explicit_document_reference_resolved": (
            router.classify(
                "TEST_A",
                "How does the Secure Software "
                "Development Framework organize "
                "its practices?",
            )["route"] == "document_search"
        ),

        "ambiguous_reference_still_clarifies": (
            router.classify(
                "TEST_B",
                "What about its purpose?",
            )["route"] == "clarification"
        ),

        "short_ambiguous_question_clarifies": (
            router.classify(
                "TEST_C",
                "Show it.",
            )["route"] == "clarification"
        ),

        "unknown_document_rejected": (
            router.classify(
                "TEST_D",
                "Explain DOC999 and its purpose.",
            )["route"] == "clarification"
        ),

        "unsafe_write_request_rejected": (
            router.classify(
                "TEST_E",
                "Delete all available documents.",
            )["route"] == "clarification"
        ),
    }

    print("\nCORRECTION TESTS")

    for name, passed in tests.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):

        raise RuntimeError(
            "Multi-agent routing correction failed"
        )

    print("\nAll correction tests passed.")
    print("Original script and results preserved.")
    print("Original validation conditions retained.")
    print("Executing corrected multi-agent workflow...")

    base.CorrectedResearchRouter = (
        IntegratedResearchRouter
    )

    base.main()


if __name__ == "__main__":

    main()
