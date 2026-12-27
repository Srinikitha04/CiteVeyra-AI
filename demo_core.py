"""Read-only evidence retrieval for the public CiteVeyra demonstration."""
from collections import Counter
import hashlib
import math
import re
from urllib.request import Request, urlopen

import pymupdf

SOURCES = {
    "CSF2": (
        "Cybersecurity Framework 2.0",
        "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=957258",
        "https://doi.org/10.6028/NIST.CSWP.29",
    ),
    "AIRMF": (
        "AI Risk Management Framework 1.0",
        "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=936225",
        "https://doi.org/10.6028/NIST.AI.100-1",
    ),
}
MAX_BYTES = 20 * 1024 * 1024
STOP = set("a an and are as at be by can do does for from how i in is it of on or that the their this to what when which who why will with would you your".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOP]


def normalized(text):
    return " ".join(text.split())


def fetch_public_pdf(source_id):
    # The URL is selected only from this fixed allowlist, never from a user input.
    title, url, _ = SOURCES[source_id]
    req = Request(url, headers={"User-Agent": "CiteVeyraPublicDemo/1.0"})
    with urlopen(req, timeout=25) as resp:
        if not resp.geturl().startswith(("https://tsapps.nist.gov/", "https://nvlpubs.nist.gov/", "https://www.nist.gov/")):
            raise ValueError("Unexpected source redirect")
        data = resp.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or not data.startswith(b"%PDF-"):
        raise ValueError("Unexpected source file")
    return data


def build_index(pdf_map):
    records = []
    for doc_id, blob in pdf_map.items():
        digest = hashlib.sha256(blob).hexdigest()
        with pymupdf.open(stream=blob, filetype="pdf") as pdf:
            if len(pdf) > 150:
                raise ValueError("Unexpected document length")
            for number, page in enumerate(pdf, 1):
                text = normalized(page.get_text())
                if not text:
                    continue
                tokens = words(text)
                records.append({"id": f"{doc_id}-P{number:03d}", "document": doc_id, "page": number,
                                "text": text, "counts": Counter(tokens), "length": len(tokens),
                                "sha256": digest})
    df = Counter(w for record in records for w in record["counts"])
    return records, df


def search(index, query, top=5):
    records, df = index
    q = set(words(query))
    if not q or not records:
        return []
    n = len(records)
    avg = sum(r["length"] for r in records) / n or 1
    result = []
    for r in records:
        score = 0.0
        for word in q:
            f = r["counts"].get(word, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[word] + .5) / (df[word] + .5))
            score += idf * f * 2.5 / (f + 1.5 * (.25 + .75 * r["length"] / avg))
        if score > 0:
            result.append((score, r))
    return sorted(result, key=lambda x: (-x[0], x[1]["id"]))[:top]


def passage(text, query, width=700):
    q = set(words(query))
    tokens = list(re.finditer(r"[A-Za-z0-9]+", text))
    positions = [m.start() for m in tokens if m.group().lower() in q]
    if not positions:
        return text[:width]
    start = max(0, positions[0] - 100)
    end = min(len(text), start + width)
    value = text[start:end]
    return ("… " if start else "") + value + (" …" if end < len(text) else "")


def render_page(blob, page_no, query):
    with pymupdf.open(stream=blob, filetype="pdf") as pdf:
        if not 1 <= page_no <= len(pdf):
            raise ValueError("Invalid PDF page")
        page = pdf[page_no - 1]
        matches = 0
        for term in sorted(set(words(query)))[:12]:
            for rect in page.search_for(term)[:25]:
                page.add_highlight_annot(rect)
                matches += 1
        return page.get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3), alpha=False).tobytes("png"), matches


def public_record(record, score, query):
    title, _, doi = SOURCES[record["document"]]
    return {"reference": record["id"], "document": title, "pdf_page": record["page"],
            "source": doi, "download_sha256": record["sha256"],
            "retrieval_score": round(score, 4), "excerpt": passage(record["text"], query)}
