# Experiment 01 — LODO geometry | Cross-domain similarity

**Status: COMPLETE (21 December 2026).** Qwen2.5-3B-Instruct; 36 transformer layers; 2 operationalized concepts (refusal and truthfulness); four domains each.

**What we tested:** Do concept-related activation directions align across domains once we remove self-inclusion from the original global-direction benchmark? How do results compare with pairwise cosine and independent random directions?

## Start here

| Need | File |
|---|---|
| **One-page overview** | This README |
| **36-layer reproducible notebook** | [01_geometry_calibration.ipynb](notebooks/01_geometry_calibration.ipynb) |
| **Random LODO + comparison notebook (CPU)** | [01b_random_baseline_and_old_vs_lodo.ipynb](notebooks/01b_random_baseline_and_old_vs_lodo.ipynb) |
| **Exact full-precision 72-row geometry table** | [geometry_summary.csv](data/geometry_summary.csv) |
| **Pair counts by concept/domain** | [pair_counts.csv](data/pair_counts.csv) |
| **Old vs LODO + N table** | [old_vs_lodo_with_N.csv](data/addendum/old_vs_lodo_with_N.csv) |
| **Per-layer comparison and random reference** | [layerwise_vs_random_lodo.csv](data/addendum/layerwise_vs_random_lodo.csv), [random_direction_reference.json](data/addendum/random_direction_reference.json) |
| **Paper figures (all formats, original bundle)** | [Download SVG/PDF/PNG ZIP](figures/Experiment01_Paper_Figures_SVG_PDF_PNG.zip) — exact source bundle |
| **Browsable paper SVGs** | [figures/](figures/) — 3 vector plots |
| **Regenerate SVG / PDF / PNG (300 dpi)** | [figures/export_paper_figures.py](figures/export_paper_figures.py) — tested CPU-only exporter |
| **Data inventory and provenance** | [data/README.md](data/README.md) |
| **Detailed audit and caveats** | [full geometry review](notes/01_full_geometry_review.md), [addendum review](notes/01b_random_baseline_review.md) |
| **What was verified** | [addendum verification notes](notes/01b_verified_artifacts.md) |

## Results at a glance (averaged over 36 layers)

| Concept | N/domain | Original self-inclusive | Corrected LODO | Pairwise |
|---|---:|---:|---:|---:|
| Refusal-related harmful/harmless prompt contrast | 91 | 0.9083 | **0.8379** | 0.7682 |
| Truthful/incorrect response contrast | 59 | 0.5902 | **0.2256** | 0.1424 |

Independent isotropic random-direction LODO mean ≈ **−0.0002** (10,000 draws of four 2048-dimensional unit vectors). The original self-inclusive score for independent random vectors ≈ **0.5**, illustrating how self-inclusion can inflate scores.

**Interpretation:** In this model and dataset, corrected refusal-related directions are more aligned across domains in all 36 layers. This is a *geometric* result, not proof of shared behavioral causality or intrinsic concept universality. Refusal domains share the same 50 harmless controls; truthfulness domains have different answer formats and less reliable directions. These need separate dataset-control experiments.

**Statistics:** 1,000 paired bootstrap draws and 1,000 sign-flip null draws per layer; 200 split-half draws. Some percentile intervals exclude their point estimates; this is not by itself evidence of a code defect. Do not claim the random-vector reference provides calibrated inferential p-values or fixes dataset confounds.

## Figures for the paper

- [Refusal: old vs LODO vs random](figures/fig_exp01_refusal_lodo_random.svg) — scalable vector figure.
- [Truthfulness: old vs LODO vs random](figures/fig_exp01_honesty_lodo_random.svg) — scalable vector figure.
- [One-figure summary: old vs LODO + N](figures/fig_exp01_summary_comparison.svg) — scalable vector figure.

**Original numerical sources now available:** [Full 80-file Kaggle ZIP](data/source_archives/ACL_Experiment_01_Full_36_Layers.zip) (exact verified original), or the [compact 74-file numerical archive](data/full_geometry_results_and_72_matrices.tar.xz) (full JSON, 72 matrices, original CSV). The [original Kaggle addendum ZIP](data/source_archives/ACL_Experiment_01_Random_Baseline_Addendum.zip) and its extracted CSV/JSON source data in [data/addendum/](data/addendum/) are both committed. Original Kaggle PNGs in the ZIP are different assets from the paper-facing SVGs in [figures/](figures/). The optional paper PDF and 300-dpi PNG exports are generated from the included data using the tested [figure exporter](figures/export_paper_figures.py).

**Historical compatibility:** Existing paths under \`acl_improvements/completed_results/\` and \`acl_improvements/notebooks/\` have intentionally been preserved; they point to the same numerical source outputs used here. The new \`experiments/01_LODO_Geometry__CrossDomain/\` is the **canonical co-author entry point**.
