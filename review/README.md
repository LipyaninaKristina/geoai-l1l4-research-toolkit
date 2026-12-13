# Evidence mapping registers

- `PRISMA_screening_836.csv`: one row per archived screening record, with original membership/reasons and final membership/reason. The final six decisions follow the contextual references identified in the final research draft; the translated reasons are concise summaries, not new screening decisions.
- `evidence_register_169.csv`: final included DOI set; original coding and analysis status columns retained. A1/A2/A3 = 38/66/65; L1–L4 measured = 27/47/139/48.
- `PRISMA_context_reclassification_6.csv`: six studies moved to context after review of 175, with original codes preserved.
- `PRISMA_flow.csv`: final record accounting. `PRISMA_source_screening_reasons_reported.csv`: manuscript-reported 438 primary-reason counts, not a newly inferred row-level classification.
- `historical/evidence_register_175_metadata.csv`: earlier eligible register; no abstract text. The original archived input workbook and full CSV package (including abstracts, original notes and figures) are separately supplied for private provenance.

The screening ledger is not a claim of an exhaustive PRISMA 2020 systematic review; historical quarantine/unresolved statuses are not equivalent to verified full-text exclusions. CSV files use UTF-8 with BOM for Excel compatibility. Exact original citation titles remain intact. No third-party PDFs are bundled.

`PRISMA_Final_169.xlsx` is a reader-friendly Excel view of the flow, reasons, 836 records, 169 studies and six reclassifications. Full audit columns remain in the CSVs.
