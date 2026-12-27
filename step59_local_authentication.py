
from __future__ import annotations

import getpass
import hashlib
import hmac
import json
import os
import secrets
import subprocess
import sys
import time
import webbrowser

from datetime import datetime
from pathlib import Path

import streamlit as st

import step55_integrated_citations as integrated

from step54_citation_pdf_viewer import (
    available_port,
    stop_process,
    wait_for_frontend,
    write_json,
    read_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "outputs"
    / "local_authentication"
)

AUTH_DIRECTORY = (
    ROOT
    / "data"
    / "local_auth"
)

CREDENTIAL_FILE = (
    AUTH_DIRECTORY
    / "credential.json"
)

PROJECT = "CiteVeyra AI"

ITERATIONS = 600_000

MAX_ATTEMPTS = 5

LOCK_SECONDS = 60

REQUIRED_OPERATIONS = {

    "unauthenticated_access_blocked",

    "invalid_login_rejected",

    "valid_login",

    "authenticated_route_allowed",

    "logout",

}


def timestamp():

    return datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )


def validate_password(password):

    if not isinstance(
        password,
        str,
    ):

        raise ValueError(
            "Password must be text"
        )

    if len(password) < 12:

        raise ValueError(

            "Password must contain at least 12 characters"

        )

    if len(password) > 256:

        raise ValueError(

            "Password exceeds maximum length"

        )


def create_credential(password):

    validate_password(
        password
    )

    salt = secrets.token_bytes(
        32
    )

    digest = hashlib.pbkdf2_hmac(

        "sha256",

        password.encode(
            "utf-8"
        ),

        salt,

        ITERATIONS,

    )

    return {

        "algorithm":
            "PBKDF2-HMAC-SHA256",

        "iterations":
            ITERATIONS,

        "salt":
            salt.hex(),

        "password_hash":
            digest.hex(),

        "created_at":
            datetime.now().isoformat(),

    }


def verify_password(password, credential):

    if not isinstance(
        password,
        str,
    ):

        return False

    if (

        not password

        or len(password) > 256

    ):

        return False

    try:

        if credential["algorithm"] != (

            "PBKDF2-HMAC-SHA256"

        ):

            return False

        iterations = int(

            credential["iterations"]

        )

        if not (

            ITERATIONS

            <= iterations

            <= 2_000_000

        ):

            return False

        salt = bytes.fromhex(

            credential["salt"]

        )

        expected = bytes.fromhex(

            credential["password_hash"]

        )

        if (

            len(salt) != 32

            or len(expected) != 32

        ):

            return False

        actual = hashlib.pbkdf2_hmac(

            "sha256",

            password.encode("utf-8"),

            salt,

            iterations,

        )

        return hmac.compare_digest(

            actual,

            expected,

        )

    except (

        KeyError,

        TypeError,

        ValueError,

        OverflowError,

    ):

        return False


def read_credential():

    return json.loads(

        CREDENTIAL_FILE.read_text(

            encoding="utf-8"

        )

    )


def setup_password():

    if CREDENTIAL_FILE.exists():

        print(

            "Existing local credential found."

        )

        return

    AUTH_DIRECTORY.mkdir(

        parents=True,

        exist_ok=True,

    )

    print()

    print(
        "Create a password for CiteVeyra AI."
    )

    print(
        "Minimum length: 12 characters."
    )

    print(
        "Typed password will not be visible."
    )

    while True:

        password = getpass.getpass(

            "Enter new password: "

        )

        confirmation = getpass.getpass(

            "Confirm password: "

        )

        if password != confirmation:

            print(
                "Passwords do not match."
            )

            continue

        try:

            credential = create_credential(
                password
            )

        except ValueError as error:

            print(error)

            continue

        with open(

            CREDENTIAL_FILE,

            "x",

            encoding="utf-8",

        ) as file:

            json.dump(

                credential,

                file,

                indent=2,

            )

        print(

            "PASS - Local password configured"

        )

        break


def record_event(run, operation):

    with open(

        Path(run)
        / "authentication_events.jsonl",

        "a",

        encoding="utf-8",

    ) as file:

        file.write(

            json.dumps({

                "operation":
                    operation,

                "time":
                    datetime.now().isoformat(),

            })

            + "\n"

        )


def attempt_login(

    password,

    credential,

    state,

    now,

):

    locked_until = state.get(

        "locked_until",

        0,

    )

    if now < locked_until:

        return "locked"

    if verify_password(

        password,

        credential,

    ):

        state["authenticated"] = True

        state["failed_attempts"] = 0

        state["locked_until"] = 0

        return "success"

    failures = (

        state.get(
            "failed_attempts",
            0,
        ) + 1

    )

    state[
        "failed_attempts"
    ] = failures

    state[
        "authenticated"
    ] = False

    if failures >= MAX_ATTEMPTS:

        state["locked_until"] = (

            now + LOCK_SECONDS

        )

        state["failed_attempts"] = 0

        return "locked"

    return "invalid"


def authentication_allowed(state):

    return (

        state.get(
            "authenticated"
        ) is True

    )


def logout_state(state):

    state[
        "authenticated"
    ] = False


def controlled_tests():

    test_password = (

        "Synthetic-Test-Password-59"

    )

    credential = (

        create_credential(
            test_password
        )

    )

    second = create_credential(
        test_password
    )

    invalid_state = {}

    invalid = attempt_login(

        "incorrect-password",

        credential,

        invalid_state,

        100,

    )

    valid_state = {}

    valid = attempt_login(

        test_password,

        credential,

        valid_state,

        100,

    )

    allowed_after_login = (

        authentication_allowed(
            valid_state
        )

    )

    logout_state(
        valid_state
    )

    locked_state = {}

    for _ in range(

        MAX_ATTEMPTS

    ):

        attempt_login(

            "incorrect-password",

            credential,

            locked_state,

            100,

        )

    locked_result = attempt_login(

        test_password,

        credential,

        locked_state,

        101,

    )

    unlocked_result = attempt_login(

        test_password,

        credential,

        locked_state,

        161,

    )

    short_rejected = False

    try:

        create_credential(
            "short"
        )

    except ValueError:

        short_rejected = True

    modified = dict(
        credential
    )

    modified["password_hash"] = (

        "0" * 64

    )

    return {

        "correct_password_accepted":

            verify_password(

                test_password,

                credential,

            ),

        "incorrect_password_rejected":

            not verify_password(

                "wrong-password",

                credential,

            ),

        "empty_password_rejected":

            not verify_password(

                "",

                credential,

            ),

        "short_password_rejected":

            short_rejected,

        "unique_random_salts":

            credential["salt"]

            != second["salt"],

        "same_password_distinct_hashes":

            credential["password_hash"]

            != second["password_hash"],

        "plaintext_not_stored":

            test_password

            not in json.dumps(
                credential
            ),

        "unauthenticated_access_denied":

            not authentication_allowed(
                {}
            ),

        "invalid_login_state":

            invalid == "invalid"

            and not authentication_allowed(

                invalid_state

            ),

        "successful_login_state":

            valid == "success"

            and allowed_after_login,

        "logout_revokes_session":

            not authentication_allowed(

                valid_state

            ),

        "session_lockout_enforced":

            locked_result == "locked",

        "session_lockout_expiry":

            unlocked_result == "success",

        "modified_password_hash_rejected":

            not verify_password(

                test_password,

                modified,

            ),

    }


def apply_theme():

    st.markdown(

        """
        <style>

        .stApp {
            background-color: #0b1322;
            color: #e2e8f0;
        }

        [data-testid="stSidebar"] {
            background-color: #111e30 !important;
        }

        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #e2e8f0 !important;
        }

        [data-testid="stSidebar"]
        [role="radiogroup"] label {
            padding: 8px 4px !important;
        }

        [data-testid="stSidebar"]
        [data-testid="stMarkdownContainer"] p {
            font-size: 14px !important;
        }

        h1, h2, h3 {
            color: #67e8f9;
        }

        </style>
        """,

        unsafe_allow_html=True,

    )


def render_login(run):

    apply_theme()

    st.title(
        PROJECT
    )

    st.caption(

        "Beyond documents. Grounded in evidence."

    )

    st.subheader(
        "Sign in to your local workspace"
    )

    st.info(

        "Enter your local password to access "
        "document collections and private PDFs."

    )

    if "cv59_auth_state" not in st.session_state:

        st.session_state[
            "cv59_auth_state"
        ] = {}

    state = st.session_state[
        "cv59_auth_state"
    ]

    remaining = max(

        0,

        math_ceil(

            state.get(
                "locked_until",
                0,
            )

            - time.time()

        ),

    )

    if remaining > 0:

        st.warning(

            f"Too many attempts. "

            f"Try again after {remaining} seconds."

        )

    with st.form(
        "cv59_login_form"
    ):

        password = st.text_input(

            "Password",

            type="password",

            max_chars=256,

            key="cv59_password",

        )

        submitted = (

            st.form_submit_button(

                "Sign in",

                type="primary",

            )

        )

    if submitted:

        result = attempt_login(

            password,

            read_credential(),

            state,

            time.time(),

        )

        if result == "success":

            record_event(

                run,

                "valid_login",

            )

            st.rerun()

        elif result == "invalid":

            record_event(

                run,

                "invalid_login_rejected",

            )

            st.error(

                "Incorrect password."

            )

        else:

            record_event(

                run,

                "invalid_login_rejected",

            )

            st.warning(

                "Login temporarily locked."

            )

    st.caption(

        "Local application only. "

        "This login does not encrypt local PDF files."

    )


def math_ceil(number):

    import math

    return math.ceil(number)


def protected_route(run):

    apply_theme()

    if "cv59_auth_state" not in st.session_state:

        st.session_state[
            "cv59_auth_state"
        ] = {}

    state = st.session_state[
        "cv59_auth_state"
    ]

    if not authentication_allowed(
        state
    ):

        record_event(

            run,

            "unauthenticated_access_blocked",

        )

        render_login(run)

        # True means do not execute the
        # underlying application body.

        return True

    st.sidebar.success(
        "Signed in"
    )

    if st.sidebar.button(

        "Sign out",

        key="cv59_logout",

    ):

        logout_state(
            state
        )

        # Remove application state, including
        # any cached view selections.

        for key in list(
            st.session_state.keys()
        ):

            if key != "cv59_auth_state":

                del st.session_state[key]

        record_event(

            run,

            "logout",

        )

        st.rerun()

    record_event(

        run,

        "authenticated_route_allowed",

    )

    return integrated._cv59_original_route()


def app_main(backend_port, run):

    run = Path(run)

    if not hasattr(

        integrated,

        "_cv59_original_route",

    ):

        integrated._cv59_original_route = (

            integrated.citation_route

        )

    integrated.citation_route = (

        lambda: protected_route(run)

    )

    integrated.ACTIVE_RUN = run

    app = (

        integrated.create_integrated_app()

    )

    app(

        int(backend_port),

        run,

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

    backend = None

    frontend = None

    tests = {}

    errors = []

    backend_started = False

    frontend_started = False

    print("=" * 60)

    print("CITEVEYRA AI")

    print(

        "STEP 59 - LOCAL AUTHENTICATION"

    )

    print("=" * 60)

    try:

        setup_password()

        tests = controlled_tests()

        for name, passed in tests.items():

            print(

                f"{'PASS' if passed else 'FAIL'}"

                f" - {name}"

            )

        if not all(tests.values()):

            raise RuntimeError(

                "Authentication tests failed"

            )

        copied = (

            integrated.prepare_runtime_config(

                run

            )

        )

        print(

            "Runtime files prepared:",

            copied,

        )

        backend_port = available_port()

        with open(

            run / "backend.log",

            "w",

            encoding="utf-8",

        ) as log:

            backend = subprocess.Popen(

                [

                    sys.executable,

                    str(

                        ROOT

                        / "scripts"

                        / "step47_fastapi_backend.py"

                    ),

                    "--serve",

                    "--port",

                    str(backend_port),

                ],

                cwd=str(ROOT),

                stdout=log,

                stderr=subprocess.STDOUT,

            )

        backend_started = (

            integrated.wait_for_backend(

                backend,

                backend_port,

            )

        )

        if not backend_started:

            raise RuntimeError(

                "NIST backend startup failed"

            )

        print(

            "PASS - NIST backend"

        )

        frontend_port = (

            available_port()

        )

        address = (

            f"http://127.0.0.1:{frontend_port}"

        )

        environment = os.environ.copy()

        environment.update({

            "STREAMLIT_THEME_BASE":
                "dark",

            "STREAMLIT_THEME_PRIMARY_COLOR":
                "#22D3EE",

            "STREAMLIT_THEME_BACKGROUND_COLOR":
                "#0B1322",

            "STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR":
                "#132238",

            "STREAMLIT_THEME_TEXT_COLOR":
                "#E2E8F0",

        })

        with open(

            run / "frontend.log",

            "w",

            encoding="utf-8",

        ) as log:

            frontend = subprocess.Popen(

                [

                    sys.executable,

                    "-m",

                    "streamlit",

                    "run",

                    str(

                        Path(__file__).resolve()

                    ),

                    "--server.address=127.0.0.1",

                    f"--server.port={frontend_port}",

                    "--server.headless=true",

                    "--browser.gatherUsageStats=false",

                    "--",

                    "--app",

                    "--backend-port",

                    str(backend_port),

                    "--run",

                    str(run),

                ],

                cwd=str(ROOT),

                env=environment,

                stdout=log,

                stderr=subprocess.STDOUT,

            )

        frontend_started = (

            wait_for_frontend(

                frontend,

                address,

            )

        )

        if not frontend_started:

            raise RuntimeError(

                "Authentication frontend startup failed"

            )

        print(

            "PASS - Authentication frontend"

        )

        print(

            f"\nApplication: {address}"

        )

        webbrowser.open(

            address

        )

        print()

        print(

            "Test incorrect password, correct password, "

            "workspace access and logout."

        )

        print(

            "Then press Ctrl+C."

        )

        while frontend.poll() is None:

            time.sleep(1)

    except KeyboardInterrupt:

        print(

            "\nStopping authentication workspace..."

        )

    except Exception as error:

        errors.append(

            str(error)

        )

        print(

            f"ERROR: {error}"

        )

    finally:

        frontend_stopped = (

            stop_process(frontend)

        )

        backend_stopped = (

            stop_process(backend)

        )

    observed = set()

    events_path = (

        run / "authentication_events.jsonl"

    )

    if events_path.exists():

        for event in read_jsonl(

            events_path

        ):

            observed.add(

                event["operation"]

            )

    passed = (

        bool(tests)

        and all(tests.values())

        and backend_started

        and frontend_started

        and REQUIRED_OPERATIONS.issubset(

            observed

        )

        and frontend_stopped

        and backend_stopped

        and not errors

    )

    status = (

        "LOCAL_AUTHENTICATION_IMPLEMENTATION_PASSED"

        if passed

        else "REVIEW_REQUIRED"

    )

    summary = {

        "project":
            PROJECT,

        "step":
            59,

        "controlled_tests":
            tests,

        "controlled_tests_passed":

            sum(

                bool(value)

                for value in tests.values()

            ),

        "controlled_tests_total":
            len(tests),

        "password_hashing":
            "PBKDF2-HMAC-SHA256",

        "password_hash_iterations":
            ITERATIONS,

        "plaintext_password_storage":
            False,

        "session_lockout_enabled":
            True,

        "maximum_failed_attempts":
            MAX_ATTEMPTS,

        "lockout_seconds":
            LOCK_SECONDS,

        "frontend_gate_implemented":
            True,

        "backend_started":
            backend_started,

        "frontend_started":
            frontend_started,

        "required_ui_operations":

            sorted(REQUIRED_OPERATIONS),

        "successful_ui_operations":

            sorted(observed),

        "required_operations_passed":

            len(

                observed

                & REQUIRED_OPERATIONS

            ),

        "backend_api_authentication":
            False,

        "multiuser_isolation":
            False,

        "file_encryption_implemented":
            False,

        "server_wide_rate_limiting":
            False,

        "public_network_exposure":
            False,

        "both_servers_stopped":

            frontend_stopped

            and backend_stopped,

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

    write_json(

        run / "authentication_summary.json",

        summary,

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


if __name__ == "__main__":

    if "--app" in sys.argv:

        port = int(

            sys.argv[

                sys.argv.index(
                    "--backend-port"
                ) + 1

            ]

        )

        run = Path(

            sys.argv[

                sys.argv.index(
                    "--run"
                ) + 1

            ]

        )

        app_main(

            port,

            run,

        )

    else:

        main()
