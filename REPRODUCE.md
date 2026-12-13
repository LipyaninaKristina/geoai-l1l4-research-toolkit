# Reproduction workflow

## Recorded versus new execution

The final original notebook and original core are retained unchanged in scientific logic. Notebook outputs and session metadata were removed. The stage split is a packaging refactor: `00_shared_runtime.py` contains common code, and `stages/` contains the five original stage functions loaded into one shared namespace by `run_stage.py`. Historical notebooks are not the final TEST configuration. Use frozen results for low-cost analysis; GPU generation is optional and costly.

| Stage | Source code | Output / purpose |
|---|---|---|
| Review 01 | `code/review/01_OpenAlex_PRISMA_historical_175.ipynb` | Reproduce historical 175-study evidence mapping from frozen inputs |
| Review 02 | `code/review/02_final_corpus_audit.py` | Verify the final 169-study ledger and core counts |
| 00 | `code/experiments/00_shared_runtime.py` | Fixed protocol/schema/prompt/revisions |
| 01–05 | `code/experiments/stages/01_data_audit.py` … `05_evaluation.py` + `run_stage.py` | Data audit, benchmark audit, initial plans, strategy verification, scoring/ablation |
| 06 | `GeoAI_06_GIS_Visualizations.py` | Map cases; CPU |
| 07 | `GeoAI_07_Error_Analysis.py` | Retrospective error analysis; CPU |
| 08 | `08_expert_analysis.py` | New packaging helper for anonymized expert CSVs; no ratings supplied |
| 09–10 | `GeoAI_09_10_CPU_Analysis.py`, `09_run.py`, `10_run.py` | Deterministic solver and fixed-plan L4 ablation; CPU |

## Set up frozen archives

Install `requirements-cpu.txt`. Copy the supplied exact `01_data.zip` into `data/` (private local file). `data/02_benchmark.zip` is already present. Create a writable working copy named `local_outputs/` of `experiments/frozen_results/`. The copied `00_protocol.json` locks the recorded model revisions without making a new network lookup. If you deliberately regenerate stages, create another separate run directory and preserve the protocol and previous outputs. Do not tune on TEST or claim held-out independence after tuning. Use the archived SHA-256 hashes and manifests.

For existing stage results, the runner resumes/skips completed stages. An example CPU-only audit:

```bash
python code/experiments/run_stage.py --stage 1 --input data --output local_outputs --work local_work
python code/experiments/run_stage.py --stage 2 --input data --output local_outputs --work local_work
python code/experiments/run_stage.py --stage 5 --input data --output local_outputs --work local_work
```

For an actual GPU rerun of stages 3–4, use the original `GeoAI_final_Colab.ipynb` with mounted Drive and correct archive paths, or `run_stage.py` with `--allow-llm`, a configured CUDA environment and `requirements-gpu.txt`. The original notebook contains the SentencePiece compatibility fix. A clean fresh run can be expensive. The original archived protocol records models, revisions, random seeds and settings; different hardware/libraries can affect generation and timings.

## GIS and diagnostics without GPU

The following Bash examples refer to an extracted repository on a local CPU environment. Use a writable directory for newly generated artifacts. Stage 06 reads benchmark, verification and evaluation archives and writes `06_gis_figures.zip` into the selected results directory; stage 07 has distinct input and output settings.

```bash
GEOAI_DRIVE_PROJECT="$PWD" GEOAI_INPUT_DIR="$PWD/data" GEOAI_ARTICLE_OUT="$PWD/local_outputs" python code/experiments/GeoAI_06_GIS_Visualizations.py
GEOAI_STAGE07_INPUT="$PWD/experiments/frozen_results" GEOAI_STAGE07_OUTPUT="$PWD/local_outputs" python code/experiments/GeoAI_07_Error_Analysis.py
python code/experiments/GeoAI_09_10_CPU_Analysis.py --input data --results experiments/frozen_results --output local_outputs --stage both
```

Stages 09/10 check the exact archived hashes, read only frozen inputs and do not download models. To regenerate rather than simply verify existing 09/10 archives, use a fresh output directory. Output timing metadata may differ. All subsets are evaluated on the same fixed records, not as independent trials.

## Historical evidence mapping

Unpack the separately provided `GeoAI_Review_Frozen_Inputs.zip` into a private local directory. Install `requirements-review.txt` and a Jupyter environment. Set `GEOAI_ARCHIVE_CSV` to the original `GeoAI_Full_Archive.csv`, `GEOAI_APPENDIX_CSV` to `GeoAI_Supplementary_Evidence_Register.csv`, and `GEOAI_OUTPUT_DIR` to a new writable folder before executing the historical notebook. The historical notebook intentionally reproduces 175, not 169. No new retrieval is required. The final audit script checks the included 169-study register and six reclassifications; it does not independently rerun all full-text screening or recreate all historical figures. The 438 exclusion-reason subgroup totals are manuscript-reported and distinct from record membership counts.

## Expert ratings

Use the blank Word instrument. Transcribe completed ratings into copies of `expert_review/blank_ratings.csv`, assigning unique pseudonymous expert codes, then run `python code/experiments/08_expert_analysis.py private/ratings_*.csv`. Do not commit filled forms. A–D: agreement and nominal alpha; `?` retained as an uncertainty category, blank and not-applicable excluded from pairwise agreement. E: descriptive ordinal distribution, median and mean. No completed rating results included. The helper is new and must be reviewed against the actual returned forms and ethics plan.
