
import re

import step38_autonomous_research_agent as base

from step37_intelligent_query_routing import QueryRouter


class CorrectedResearchRouter(QueryRouter):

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

            match = re.match(
                r"^\s*(?:explain|describe|discuss|"
                r"compare|analy[sz]e)\s+"
                r"(.+?)\s+and\s+(?:its|their)\s+(.+)$",
                question,
                flags=re.I,
            )

            if match:

                topic = match.group(1).strip()
                aspect = match.group(2).strip()

                if (
                    len(topic.split()) >= 2
                    and aspect
                ):

                    rewritten = (
                        f"Explain {topic}. "
                        f"Explain the {aspect} "
                        f"of {topic}."
                    )

                    checked = super().classify(
                        session_id,
                        rewritten,
                    )

                    if checked["route"] == "document_search":

                        return self.decision(
                            "document_search",
                            "Explicit topic resolves "
                            "reference within question",
                            query=question,
                        )

        return decision


def main():

    print("=" * 60)
    print("CITEVEYRA AI")
    print("STEP 38A - RESEARCH ROUTING CORRECTION")
    print("=" * 60)

    router = CorrectedResearchRouter({})

    tests = {

        "explicit_topic_with_pronoun": (
            router.classify(
                "TEST_A",
                "Explain zero trust architecture "
                "and its relationship to cybersecurity risk.",
            )["route"] == "document_search"
        ),

        "ambiguous_reference_still_rejected": (
            router.classify(
                "TEST_B",
                "What about its purpose?",
            )["route"] == "clarification"
        ),

        "ambiguous_command_still_rejected": (
            router.classify(
                "TEST_C",
                "Show it.",
            )["route"] == "clarification"
        ),

        "ordinary_research_preserved": (
            router.classify(
                "TEST_D",
                "Explain secure software development.",
            )["route"] == "document_search"
        ),

        "write_operation_still_rejected": (
            router.classify(
                "TEST_E",
                "Delete all available documents.",
            )["route"] == "clarification"
        ),
    }

    for name, passed in tests.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    if not all(tests.values()):

        raise RuntimeError(
            "Research routing correction failed"
        )

    print("\nAll correction tests passed.")
    print("Original Step 38 script preserved.")
    print("Original validation conditions retained.")
    print("Executing corrected research agent...\n")

    base.QueryRouter = CorrectedResearchRouter

    base.main()


if __name__ == "__main__":
    main()
