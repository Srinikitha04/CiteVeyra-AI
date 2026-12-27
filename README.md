# CiteVeyra AI

**Beyond documents. Grounded in evidence.**

Developed by **Mangaiahgari Sri Nikhitha**

## Overview

CiteVeyra AI is a local document intelligence research prototype that combines retrieval-augmented generation (RAG), semantic search, local LLM inference and original-PDF citation inspection. It is designed to make document retrieval and provisional AI findings easier to inspect and review.

## Features demonstrated in the original local workspace

- NIST knowledge library and evidence retrieval
- Private PDF upload, separate indexing and document-specific questioning
- Citation inspection with exact-phrase highlighting
- Evidence report generation in PDF, CSV and JSON
- Local sign-in with username, email or mobile identifiers and recovery-code reset
- Historical audit snapshot, performance dashboard and human evaluation

## Architecture

```mermaid
flowchart TD
    UI[Streamlit local workspace] --> N[NIST retrieval backend - FastAPI]
    UI --> P[Private PDF validation and separate index]
    N --> R[Retrieval and local LLM]
    P --> R
    R --> A[Provisional answers or abstention]
    A --> V[PDF citation viewer and evidence reports]
    V --> H[Human review and evaluation]
```

**Technology stack:** Python, Streamlit, FastAPI, Sentence Transformers, FAISS, NumPy, local LLM inference and PyMuPDF.

## Measured results

The following are historical results reported by the original local project runs, not results reproduced from this source snapshot.

| Metric | Result |
|---|---:|
| NIST documents | 15 |
| Original indexed chunks | 10,442 |
| Held-out questions processed | 13/13 |
| Source reference integrity checks | 130/130 |
| Fully correct answerable cases | 2/11 (18.18%) |
| Partially correct answerable cases | 9/11 |
| Observed abstentions | 2 |
| Reviewer-rated correct abstentions | 0/2 |
| Functional regression tests | 19/19 |
| Final validation tests | 10/10 |
| Historical local HTTP benchmark | 15/15 successful |
| Concurrent retrieval throughput (3 workers) | 23.27 requests/second |

The small local benchmark is not a production-scale load test. Human ratings were project-reviewer assessments with AI assistance, not independent validation. Citation integrity is not semantic accuracy.

## Repository contents

- `scripts/`: screened Python source snapshot, including document processing, retrieval, RAG, evaluation, API and UI implementation examples.
- `environment_versions.txt`: descriptive inventory of the original environment, not a tested dependency lockfile.
- `package_manifest.json`: original source-review manifest and hashes.
- `SOURCE_REVIEW.md`: scope, reproducibility limitations and publication checklist.

## Running the application

The original Windows installation uses its existing Conda environment, original data and generated artifacts, local model, support modules and configuration. Its local launcher is `Start_CiteVeyra_AI.cmd`.

**This repository is a source-only portfolio snapshot, not a standalone runnable distribution.** The launcher, final account upgrade, some other source files, supporting `documind` modules, original PDFs, datasets, embeddings, models, credentials and runtime artifacts are not included. No clean-environment installation or runtime reproduction has been established. Do not interpret the environment inventory as installation instructions.

## Privacy and limitations

- The original local single-user login is an application gate, not production access control. Contact identifiers are not verified by email or SMS, and local PDFs are not encrypted by the application.
- Private PDFs and reports are excluded from this snapshot.
- Native PDF text is supported; the final application does not implement OCR for scanned PDFs.
- Exact phrase highlights locate source text but do not prove that an AI claim is correct.
- The audit log is historical, not an externally signed immutable live ledger.
- Answer completeness and evaluation on a newly frozen independent test set remain future work.

## Future work

Improve context selection and answer completeness, claim-level citation attribution, OCR, continuous audit logging, identity verification, and independent evaluation before considering deployment.
