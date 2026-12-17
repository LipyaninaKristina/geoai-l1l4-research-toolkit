# Frozen input and visualization assets

The exact original archives are maintained separately where not included in the public repository; they are not silently reconstructed. Requests for access may be addressed to the corresponding author (kh.lipianina@wunu.edu.ua), subject to applicable rights and conditions. Keep the byte-identical ZIP files; the experimental protocol checks their SHA-256 hashes.

- `01_data.zip`: original input snapshots, including the full HSL GTFS feed originally retained for private provenance. **Keep this archive private until the redistribution decision and mixed-source database licensing have been approved.** Store it locally as `data/01_data.zip` for exact reproduction. Do not substitute a newly downloaded feed and claim identical reproduction.
- `02_benchmark.zip`: 144 tasks (24 DEV + 120 TEST), structured intents, processed city snapshots and reference outputs. Included in `data/`; held-out answers are now archived, not inputs to model prompts. Do not use them for further TEST tuning.
- `06_gis_figures.zip`: all 30 map cases, the two-area overview and PNG/SVG outputs, along with case selection and checksums. Store in a local copy of `experiments/frozen_results/` if needed. It can be a GitHub Release asset after rights review.
- `GeoAI_Review_Frozen_Inputs.zip`: original historical review sources, registry workbook and 175-study result archive. Local/private provenance package; check reuse rights for third-party abstracts and source notes before public distribution. The final 169-study registry is already included as a separate file in the repository.

## Checksums
- `01_data.zip`: `fa8a047f728009485b3548cb7c513e70d41b81449fdf8c6620d68326735d1600`
- `02_benchmark.zip`: `212df96efb5f7ecf710a91272205b5eca5d11f1c07f42de0b8c776bd53e24949`
- `06_gis_figures.zip`: `8722ba5af199f2a3e3e77a7d089a3ec9817f22b2cc6d87c6eae58315a4b230c0`
