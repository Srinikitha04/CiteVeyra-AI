# Source snapshot review

This portfolio copy preserves all 80 Python source files from the supplied screened archive byte-for-byte. The original manifest is retained, including its original publication-review and runtime-reproduction flags.

## Checks performed on the supplied archive

- ZIP member CRC verification: passed.
- SHA-256 agreement with the original source manifest: 80/80.
- Python AST syntax parsing: 80/80.
- Additional pattern screening of source text for common API key formats, private-key markers, email addresses, Indian mobile-number candidates, personal Windows paths and the developer-name pattern: no matches. A synthetic test password was identified in a local authentication test; it is not represented as a real account secret.

These are limited static checks, not a guarantee that all sensitive data, security defects or third-party content have been identified. The application was not executed as part of this review.

## Missing source and runtime components

The original packaging process withheld four source files for manual review, including the advanced RAG, architecture comparison, account UI upgrade and packaging utilities. The snapshot also excludes later documentation/launcher scripts and supporting `documind` modules referenced by the included code. Some included scripts depend on these missing components. Runtime data, local credentials, models, indexes and private documents remain excluded.

## Before public publication

- Manually inspect source strings, comments, examples and configurations for private or employer/client information and secrets.
- Confirm you have permission to publish all source and any third-party materials.
- Choose a license only if you have the rights and wish to grant those terms.
- Retain the README reproducibility limitations. Do not describe this snapshot as a runnable installer or production-ready service.
- Add only screenshots made with public NIST or synthetic documents; redact usernames, personal contact details and local paths. Do not publish private evidence exports.
