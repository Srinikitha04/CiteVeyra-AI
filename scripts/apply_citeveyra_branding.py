import hashlib
import html
import re

from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]

OUTPUTS = ROOT / "outputs"

BRAND = "CiteVeyra AI"

LEGACY = re.compile(
    r"DocuMind\s+AI",
    re.IGNORECASE
)


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def replace_heading(match):
    return LEGACY.sub(
        BRAND,
        match.group(0)
    )


sources = sorted(

    path

    for path in OUTPUTS.rglob("*dashboard.html")

    if not path.name.startswith("citeveyra_")
)

original_hashes = {
    path: sha(path)
    for path in sources
}

links = []

print("=" * 60)
print("CITEVEYRA AI - PROJECT BRANDING")
print("=" * 60)

for source in sources:

    text = source.read_text(
        encoding="utf-8-sig"
    )

    # Update visible headings and page titles.
    # Historical JSON metrics remain unchanged.

    branded = re.sub(

        r"<(title|h1|h2|h3)\b[^>]*>.*?</\1>",

        replace_heading,

        text,

        flags=re.IGNORECASE | re.DOTALL
    )

    destination = source.with_name(
        "citeveyra_" + source.name
    )

    destination.write_text(
        branded,
        encoding="utf-8"
    )

    relative = destination.relative_to(
        OUTPUTS
    ).as_posix()

    links.append(
        f'<li><a href="{html.escape(quote(relative))}" '
        f'target="_blank">'
        f'{html.escape(relative)}</a></li>'
    )

    print("REBRANDED:", destination.name)


for path, digest in original_hashes.items():

    if sha(path) != digest:

        raise RuntimeError(
            f"Original dashboard changed: {path}"
        )


index = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">

<title>CiteVeyra AI | Project Dashboards</title>

<style>

body {
    background: #0b1220;
    color: #e2e8f0;
    font-family: Segoe UI, Arial;
    padding: 35px;
    line-height: 1.7;
}

h1 {
    color: #5eead4;
    font-size: 42px;
    margin-bottom: 0;
}

li {
    background: #17243a;
    padding: 14px;
    margin: 12px 0;
    border-radius: 8px;
}

a {
    color: #67e8f9;
    text-decoration: none;
}

a:hover {
    text-decoration: underline;
}

p {
    color: #94a3b8;
}

</style>
</head>

<body>

<h1>CiteVeyra AI</h1>

<h2>Agentic Document Intelligence</h2>

<p>Beyond documents. Grounded in evidence.</p>

<p>
Historical experiment records retain the original
internal project identifier.
</p>

<h2>Project Dashboards</h2>

<ul>
__LINKS__
</ul>

</body>
</html>
"""

index = index.replace(
    "__LINKS__",
    "\n".join(links)
)

master = (

    OUTPUTS
    / "citeveyra_dashboard_index.html"
)

master.write_text(
    index,
    encoding="utf-8"
)

print("\nRebranded dashboards:", len(sources))

print("Original dashboards preserved:", True)

print("Master dashboard:", master)

print("CITEVEYRA BRANDING COMPLETED")