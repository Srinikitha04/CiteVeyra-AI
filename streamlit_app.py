"""Public, read-only CiteVeyra AI evidence-search demo. Run with Streamlit."""
import csv
import io
import json

import streamlit as st
from demo_core import SOURCES, fetch_public_pdf, build_index, search, render_page, public_record

st.set_page_config(page_title="CiteVeyra AI | Public Demo", page_icon="📚", layout="wide")

@st.cache_data(ttl=86400, show_spinner=False, max_entries=1)
def load_corpus():
    pdfs, failures = {}, {}
    for key in SOURCES:
        try:
            pdfs[key] = fetch_public_pdf(key)
        except Exception:
            failures[key] = "Official source temporarily unavailable."
    return pdfs, failures, build_index(pdfs)

st.sidebar.title("CiteVeyra AI")
st.sidebar.caption("Public evidence workspace")
nav = st.sidebar.radio("Navigate", ["Evidence search", "Knowledge library", "Project overview"])
st.sidebar.info("Read-only demo. No account, private uploads or local LLM.")
st.title("CiteVeyra AI")
st.caption("Beyond documents. Grounded in evidence.")

if nav == "Project overview":
    st.header("Document Intelligence")
    st.write("Developed by Mangaiahgari Sri Nikhitha.")
    st.write("The original local research prototype integrates RAG, FastAPI, local LLM inference, private PDF processing and citation inspection. This deployment demonstrates a limited, live public-document evidence workflow using keyword-based BM25 retrieval, not LLM-generated answers.")
    for col, (label, value) in zip(st.columns(3), [("Original NIST PDFs", "15"), ("Original indexed chunks", "10,442"), ("Functional regression tests", "19/19")]):
        col.metric(label, value)
    st.caption("Historical results from the original local workspace, not metrics from this hosted demo.")
    st.write("Original held-out evaluation: 130/130 source references verified; 2/11 fully correct answerable cases (18.18%). Citation integrity is not semantic accuracy.")
    st.markdown("[Source-code portfolio](https://github.com/Srinikitha04/CiteVeyra-AI)")
    st.stop()

with st.spinner("Loading official NIST PDFs…"):
    try:
        pdfs, failures, index = load_corpus()
    except Exception:
        st.error("The public corpus could not be indexed. Please retry later.")
        st.stop()
for key, msg in failures.items():
    st.warning(f"{SOURCES[key][0]}: {msg}")
if not pdfs:
    st.error("The public source documents are currently unavailable.")
    st.stop()

if nav == "Knowledge library":
    st.header("Public knowledge library")
    st.caption("PDFs are downloaded from fixed official NIST sources; page numbers refer to the original PDF.")
    for code, blob in pdfs.items():
        title, _, doi = SOURCES[code]
        st.subheader(title)
        st.markdown(f"[Official publication]({doi})")
        st.download_button("Original PDF", blob, file_name=code+".pdf", mime="application/pdf", key=code)
    st.stop()

st.header("Search public evidence")
c1, c2 = st.columns(2)
c1.metric("Available public PDFs", len(pdfs))
c2.metric("Indexed pages", len(index[0]))
st.caption("Enter public subject terms only. Retrieval scores measure keyword relevance, not answer correctness.")
with st.form("search"):
    query = st.text_input("Search query", placeholder="e.g. cybersecurity governance", max_chars=300)
    top = st.slider("Maximum results", 1, 10, 5)
    submitted = st.form_submit_button("Search evidence", type="primary")
if submitted:
    st.session_state["demo_query"] = query.strip()
    st.session_state["demo_top"] = top
q = st.session_state.get("demo_query", "")
if not q:
    st.info("Search a topic from the public NIST knowledge library.")
    st.stop()
results = search(index, q, st.session_state.get("demo_top", 5))
if not results:
    st.warning("No matching public evidence found. Try different terms.")
    st.stop()
public = [public_record(r, score, q) for score, r in results]
left, right = st.columns([1, 1.15], gap="large")
with left:
    st.subheader("Retrieved evidence")
    selected = st.radio("Select a source page", range(len(public)), format_func=lambda i: f'{public[i]["document"]} · PDF page {public[i]["pdf_page"]}')
    for row in public:
        with st.expander(f'{row["reference"]} · score {row["retrieval_score"]:.2f}', expanded=row is public[selected]):
            st.write(row["excerpt"])
            st.markdown(f'[Official NIST publication]({row["source"]})')
    st.subheader("Evidence export")
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(public[0]))
    writer.writeheader()
    writer.writerows(public)
    st.download_button("Download source evidence CSV", csv_buffer.getvalue(), "citeveyra_public_evidence.csv", "text/csv")
    st.download_button("Download source evidence JSON", json.dumps(public, indent=2, ensure_ascii=False), "citeveyra_public_evidence.json", "application/json")
with right:
    row = public[selected]
    rec = results[selected][1]
    st.subheader("Original PDF page")
    st.caption(f'{row["document"]} · PDF page {row["pdf_page"]}')
    try:
        png, matches = render_page(pdfs[rec["document"]], rec["page"], q)
        st.image(png, use_container_width=True)
        st.caption(f"Keyword highlights: {matches}. The source PDF is not modified. Highlights do not establish semantic support.")
    except Exception:
        st.warning("Page preview unavailable; the source publication remains linked.")
    with st.expander("Source metadata"):
        st.code(row["download_sha256"], language=None)
        st.caption("SHA-256 of the downloaded bytes; not an independently authenticated checksum.")
