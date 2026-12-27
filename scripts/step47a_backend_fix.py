
import ast
import re
import shutil

from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]

TARGET = ROOT / "scripts" / "step47_fastapi_backend.py"


def main():

    print("=" * 60)
    print("CITEVEYRA AI")
    print("STEP 47A - BACKEND INTEGRATION FIX")
    print("=" * 60)

    if not TARGET.is_file():

        raise FileNotFoundError(TARGET)

    original = TARGET.read_text(
        encoding="utf-8-sig"
    )

    updated = original

    old_import = (
        "from step27_multi_document_qa import load_corpus"
    )

    new_import = (
        "from step27_multi_document_qa import "
        "load_corpus, load_documents"
    )

    if new_import not in updated:

        if old_import not in updated:

            raise RuntimeError(
                "Expected import not found"
            )

        updated = updated.replace(
            old_import,
            new_import,
            1
        )

    pattern = (
        r"(self\.retriever\s*=\s*"
        r"ContextualRetriever\(\s*"
        r"self\.rows,\s*"
        r"self\.vectors,\s*)"
        r"self\.documents"
        r"(\s*,\s*self\.model_path\s*\))"
    )

    updated, replacements = re.subn(
        pattern,
        r"\g<1>load_documents()\g<2>",
        updated
    )

    if replacements == 0:

        fixed_pattern = (
            r"ContextualRetriever\(\s*"
            r"self\.rows,\s*"
            r"self\.vectors,\s*"
            r"load_documents\(\)"
        )

        if not re.search(
            fixed_pattern,
            updated
        ):

            raise RuntimeError(
                "Expected retriever constructor not found"
            )

    elif replacements != 1:

        raise RuntimeError(
            "Unexpected number of replacements"
        )

    ast.parse(updated)

    compile(
        updated,
        str(TARGET),
        "exec"
    )

    if updated != original:

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        backup = TARGET.with_name(
            f"{TARGET.stem}_{timestamp}.bak"
        )

        shutil.copy2(
            TARGET,
            backup
        )

        TARGET.write_text(
            updated,
            encoding="utf-8"
        )

        print("Original code backed up:", backup)

    else:

        print("Correction already applied.")

    print("PASS - Document loader import")
    print("PASS - Retriever metadata correction")
    print("PASS - Python syntax validation")
    print("PASS - Existing source files preserved")
    print()
    print("BACKEND_CORRECTION_APPLIED")
    print("Run Step 47 to verify all HTTP tests.")


if __name__ == "__main__":
    main()
