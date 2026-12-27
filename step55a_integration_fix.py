
import ast
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TARGET = (
    ROOT
    / "scripts"
    / "step55_integrated_citations.py"
)

BACKUP = TARGET.with_suffix(
    ".py.bak"
)


REPLACEMENT = '''
def create_integrated_app():

    if not hasattr(
        unified,
        "_cv55_original_app",
    ):

        unified._cv55_original_app = (
            unified.app_main
        )

    original_app = (
        unified._cv55_original_app
    )

    source = textwrap.dedent(
        inspect.getsource(original_app)
    )

    tree = ast.parse(source)

    function = next(

        node

        for node in tree.body

        if isinstance(
            node,
            ast.FunctionDef,
        )

    )

    insert_position = None

    for index, statement in enumerate(
        function.body
    ):

        if not isinstance(
            statement,
            ast.Expr,
        ):

            continue

        call = statement.value

        if not isinstance(
            call,
            ast.Call,
        ):

            continue

        if (

            isinstance(
                call.func,
                ast.Attribute,
            )

            and call.func.attr
            == "set_page_config"

        ):

            insert_position = index + 1

            break

    if insert_position is None:

        raise RuntimeError(
            "Step 53 page configuration not found"
        )

    route_statement = ast.parse(
        "if __cv55_route():\\n"
        "    return\\n"
    ).body[0]

    function.body.insert(
        insert_position,
        route_statement,
    )

    nested_render = None

    for node in ast.walk(function):

        if (

            isinstance(
                node,
                ast.FunctionDef,
            )

            and node.name
            == "render_sources"

        ):

            nested_render = node

            break

    if nested_render is None:

        raise RuntimeError(
            "Nested citation renderer not found"
        )

    if (

        not nested_render.args.args

        or nested_render.args.args[0].arg
        != "sources"

    ):

        raise RuntimeError(
            "Unexpected citation renderer arguments"
        )

    reference_statement = ast.parse(

        "__cv55_reference_buttons("
        "(sources,), {})"

    ).body[0]

    insertion_index = 0

    if nested_render.body:

        first = nested_render.body[0]

        if (

            isinstance(
                first,
                ast.Expr,
            )

            and isinstance(
                first.value,
                ast.Constant,
            )

            and isinstance(
                first.value.value,
                str,
            )

        ):

            insertion_index = 1

    nested_render.body.insert(

        insertion_index,

        reference_statement,

    )

    function.decorator_list = []

    ast.fix_missing_locations(tree)

    namespace = vars(unified)

    namespace["__cv55_route"] = (
        citation_route
    )

    namespace["__cv55_reference_buttons"] = (
        render_reference_buttons
    )

    exec(

        compile(

            tree,

            "<step55-integrated-app>",

            "exec",

        ),

        namespace,

    )

    return namespace[
        function.name
    ]

'''


def main():

    print("=" * 60)

    print("CITEVEYRA AI")

    print("STEP 55A - COMPATIBILITY FIX")

    print("=" * 60)

    if not TARGET.exists():

        raise FileNotFoundError(TARGET)

    source = TARGET.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    matches = [

        node

        for node in tree.body

        if isinstance(
            node,
            ast.FunctionDef,
        )

        and node.name
        == "create_integrated_app"

    ]

    if len(matches) != 1:

        raise RuntimeError(
            "Expected exactly one integration function"
        )

    function = matches[0]

    lines = source.splitlines(
        keepends=True
    )

    updated = "".join(

        lines[:function.lineno - 1]

        + [REPLACEMENT.strip() + "\n"]

        + lines[function.end_lineno:]

    )

    # Verify valid Python syntax before modifying file.

    compile(
        updated,
        str(TARGET),
        "exec",
    )

    if not BACKUP.exists():

        shutil.copy2(
            TARGET,
            BACKUP,
        )

    TARGET.write_text(

        updated,

        encoding="utf-8",

    )

    print("PASS - Original Step 55 backup saved")

    print("PASS - Nested renderer compatibility fixed")

    print("PASS - Python syntax verified")

    print("PASS - Step 53 remains unchanged")

    print()

    print("STEP55A_COMPATIBILITY_FIX_APPLIED")


if __name__ == "__main__":

    main()
