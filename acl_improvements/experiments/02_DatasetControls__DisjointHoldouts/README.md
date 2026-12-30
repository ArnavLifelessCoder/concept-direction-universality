# Experiment 02 — Dataset controls + strictly disjoint holdouts

**Status: Stage 02a CPU preparation COMPLETE (29 Dec 2026), independently audited; Stage 02b GPU extraction NOT RUN.**

## Archived GPU pilot (independently validated)

**[Open the full 02b audited results folder](results/2026-12-30_gpu_pilot_3layers/)**. Includes **[complete original per-domain geometry JSON](results/2026-12-30_gpu_pilot_3layers/geometry_results.json)**, **[original geometry CSV](results/2026-12-30_gpu_pilot_3layers/geometry_summary.csv)**, **[paired-difference CSV](results/2026-12-30_gpu_pilot_3layers/paired_deltas_exploratory.csv)**, **[source tensor-file SHA256 manifest](results/2026-12-30_gpu_pilot_3layers/SOURCE_SHA256_MANIFEST.json)**, and **[3 figures in SVG/PDF/PNG](results/2026-12-30_gpu_pilot_3layers/figures/)**. Download the **[numerical and figure archive](results/2026-12-30_gpu_pilot_3layers/Experiment02b_AUDITED_NUMERICAL_AND_FIGURES_ONLY.zip)** for co-author review. Source ZIP and 48 raw `.pt` tensors are **not included** in that numerical-only archive.

**Original raw-tensor source ZIP**: `ACL_Experiment_02b_GPU_Pilot.zip`, SHA256 `dbfda454308c347f79a7e8015e061e31103810e1728dcb44aa027c1585061eef` (16,452,079 bytes). Preserve it separately; once copied locally, run `python results/2026-12-30_gpu_pilot_3layers/verify_original_02b_zip.py --zip /path/to/ACL_Experiment_02b_GPU_Pilot.zip` from this experiment folder. Raw activation tensors are **not yet archived in the GitHub repository**.

## Experiment 02b — pilot completed and audited; reproduction instructions

**[Import the Experiment 02b Kaggle GPU notebook](notebooks/02b_shared_vs_disjoint_gpu_pilot.ipynb)**. Set **GPU T4** (T4×2 also works), Internet ON and Run All. The notebook first verifies all 18 audited 02a core-file hashes and runs CPU synthetic tests; it then loads Qwen2.5-3B-Instruct 4-bit **once** and extracts layers **5, 18, 30** for both refusal conditions. It computes matched-sample reliability, original geometry metrics, and paired exploratory differences, saving original condition-separated activation tensors plus JSON/CSV and SVG/PDF/PNG figures.

Expected downloadable output: `ACL_Experiment_02b_GPU_Pilot.zip` (48 `.pt` activation caches plus provenance, 3×3 figure files, checksums and numeric reports). **Upload the ZIP here before interpreting any results.** This does not process heldout evaluation prompts, run Arnav's broader replication notebook, or claim controlled domain matching. The benign pools differ sharply in diversity (shared: 43 unique controls/domain; disjoint: 12–13/domain), so this is a sensitivity pilot only. Bootstraps are descriptive, not calibrated significance tests under repeated benign-control dependence. Source code: [exp02b_gpu_pilot.py](exp02b_gpu_pilot.py), synthetic/real checksum tests: [test_exp02b_gpu_pilot.py](tests/test_exp02b_gpu_pilot.py).

## Experiment 02b — audited three-layer GPU sensitivity pilot (30 December 2026)

**[Open audited results](results/2026-12-30_gpu_pilot_3layers/)** — independently verified **569 / 569 checks** from the user-uploaded Qwen activations at layers **5, 18, 30**. [Audit](results/2026-12-30_gpu_pilot_3layers/AUDIT.md), [complete machine-readable summary](results/2026-12-30_gpu_pilot_3layers/validation.json), and [results table](results/2026-12-30_gpu_pilot_3layers/geometry_summary_independent.csv).

**Observed shared vs disjoint LODO**: L5 **0.8205 vs 0.7246**, L18 **0.8310 vs 0.7916**, L30 **0.8667 vs 0.8155**. All are still high, but shared-control alignment is higher. Not causal isolation: the disjoint condition has only 12–13 unique generic controls/domain rather than the shared condition's 43, and benign controls repeat within domains. The originally uploaded binary tensor ZIP (16.45 MB, SHA pinned in audit) has **not been uploaded as a GitHub binary** in this stage; it must be preserved separately. **02b is a validated 3-layer pilot; Experiment 02 final is still open.**

## Validated Kaggle outputs — co-author start here

- **[Independent archive audit and scientific limitations](results/2026-12-29_cpu_preparation/AUDIT.md)** — 151/151 checks of the original uploaded ZIP passed.
- **[Reproduced preparation ZIP](results/2026-12-29_cpu_preparation/Experiment02a_Preparation_REPRODUCED.zip)** — complete 32-file reconstruction from the same notebook and source data, not the user's byte-identical uploaded ZIP.
- **[Exact original user-uploaded SHA-256 and 18 matching core file hashes](results/2026-12-29_cpu_preparation/SOURCE_OUTPUT_CORE_SHA256.json)** — all 18 core numerical datasets/manifests/QA files agree byte-for-byte.
- **[QA report](results/2026-12-29_cpu_preparation/reports/qa_report.json)** and **[extraction](results/2026-12-29_cpu_preparation/manifests/extraction_prompts.jsonl) / [evaluation](results/2026-12-29_cpu_preparation/manifests/heldout_evaluation_prompts.jsonl) manifests**.
- **[Four figures in SVG/PDF/PNG](results/2026-12-29_cpu_preparation/figures/)**, **[shared](results/2026-12-29_cpu_preparation/conditions/shared/refusal/) / [disjoint](results/2026-12-29_cpu_preparation/conditions/disjoint/refusal/) refusal conditions**, and **[truthfulness extraction](results/2026-12-29_cpu_preparation/conditions/honesty_extraction/honesty/)**.
- Original user-uploaded ZIP SHA-256: 1dd29475af8ffd3b0e3328eb52e46f8fa837a3a251bba0f38928e1bf1e445b6d. The GitHub ZIP is regenerated; exact original ZIP binary is not represented as committed.

**Validated counts:** refusal 4 × (70 extraction + 20 eval); truthfulness 4 × (39 extraction + 20 eval); zero extraction-vs-evaluation prompt overlap and zero disjoint benign-control overlap across domains. **Important:** shared condition has 43 unique benign controls/domain; disjoint has just 13/13/12/12, so this pilot is not a clean causal test of sharedness.


**Question:** Does refusal still look unusually cross-domain aligned once we remove the *identical* harmless control texts shared across domains? Can we establish leakage-free held-out evaluation prompts for both concepts?

This is the canonical co-author entry point. **Experiment 01 stays complete and unchanged.**

## Optional Kaggle CPU reproduction (02a already completed)

**[02a_prepare_controls_and_holdouts.ipynb](notebooks/02a_prepare_controls_and_holdouts.ipynb)**

1. Open/import the notebook in Kaggle. Select **CPU**, Internet ON for the first repository clone.
2. Click **Run All**. It first tests the preparation code on small synthetic examples.
3. Expect four refusal domains with **70 extraction + 20 held-out** prompts each, and four truthfulness domains with **39 extraction + 20 held-out** prompts each.
4. Confirm all **disjoint** benign-control overlap counts between refusal domains are **0**.
5. Download **ACL_Experiment_02_Preparation_Manifests.zip** only for independent reproduction; compare numerical SHA-256 values with the audited archive.

**No GPU or model download is needed for stage 02a. Do not call Experiment 02 complete after this.**

## What is created

| Output location under outputs/prepared | Meaning |
|---|---|
| conditions/shared/refusal | Original common harmless pool, but with 70 matched harmful extraction prompts/domain |
| conditions/disjoint/refusal | Identical harmful prompts, different harmless pools with NO cross-domain exact-text overlap |
| conditions/honesty_extraction/honesty | Balanced truthfulness subset retaining true/false paired responses |
| manifests/extraction_prompts.jsonl | Identities, source indices and SHA-256 hashes for direction extraction |
| manifests/heldout_evaluation_prompts.jsonl | Distinct test inputs NOT used in this experiment's extraction |
| reports/qa_report.json, split_counts.csv | Counts, overlap checks, source provenance and answer-length summaries |
| reports/*_review_template.csv | Human review requested for benign topic-match and truthfulness style/correctness |
| figures/*.svg, *.pdf, *.png | Four QA figures; editable vector + 300-dpi raster |
| reports/FINAL_SHA256_MANIFEST.json | Hashes of generated files for co-author verification |

**Crucial limitation:** Existing harmless pool contains only 50 distinct generic prompts. Disjoint controls allocate about 12–13 to each domain and repeat them inside that domain. This is a **sensitivity pilot**, not independently curated domain-matched controls. Altered similarity might reflect different neutral prompt contents or reduced control diversity, not just removal of shared stimuli.

**Truthfulness:** Math has only 59 available source pairs. After reserving 20 untouched evaluation prompts, 39 remain for extraction per domain. They require manual verification for answer correctness and style comparability; no claim of reliable truthfulness directions is made from these manifests.

## Experimental analysis plan

Read [DESIGN.md](DESIGN.md). Once the CPU manifests have been checked, a separate GPU stage will extract activations from the two refusal conditions **to separate caches**. It will compare LODO and pairwise cosines on the *same harmful prompts*, with reliability and paired uncertainty. Genuine human-reviewed domain-matched controls and repeat allocations are still needed for a strong paper claim.

**Important:** No real GPU/model results are generated by stage 02a. Previously published Experiment 01 activation data, results and paper figures will not be overwritten or mixed.

## Archive policy

**The audited 02a data, metrics, figures and reproduced ZIP are now committed in [results/2026-12-29_cpu_preparation/](results/2026-12-29_cpu_preparation/).** Future GPU/02b outputs must go into a distinct dated result folder with raw metadata, numerical tables, condition-specific caches or cache provenance, and SVG/PDF/300-dpi PNG plots. Do not describe the entire Experiment 02 as finished until the controlled GPU analysis is audited.

## Alternative command-line run (CPU)

From the repository root, run:

    python acl_improvements/experiments/02_DatasetControls__DisjointHoldouts/tests/test_exp02_controls.py
    python acl_improvements/experiments/02_DatasetControls__DisjointHoldouts/exp02_controls.py

The preparation rebuilds the standard prompt-based refusal SOURCE files from the original committed inputs at cap 120, without changing Experiment 01 outputs.
