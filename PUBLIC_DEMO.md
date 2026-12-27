# CiteVeyra AI — public evidence demo

This separate hosted demonstration uses fixed official NIST documents, live BM25 page retrieval, PDF page rendering with keyword highlighting, and CSV/JSON download. No private files, authentication data, custom user uploads, local backend port or LLM model are required. It is not the full original RAG application. The public site must not be used for sensitive questions or personal documents.

## Run locally

Install the included requirements in a suitable virtual environment, then run:

```bash
python -m streamlit run streamlit_app.py
```

The public demo downloads two official NIST PDFs over HTTPS at startup and caches them. It displays a clear availability message if a source is unreachable. Any external hosting service can keep access logs; no promise of confidentiality is made.

## Deploy

Commit streamlit_app.py, demo_core.py, requirements.txt and PUBLIC_DEMO.md to the source-only portfolio repository. Select streamlit_app.py as the Community Cloud entrypoint, main branch, Python 3.12. No application secrets are needed. The full local app is not deployed by this entrypoint.

Original prototype results in the overview are historical and are not the measured quality of this demo. The demo is extractive; it does not generate answers using an LLM.
