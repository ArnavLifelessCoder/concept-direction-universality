# Paper figures — Experiment 01

**[Download all 3 original publication-ready figures in SVG, PDF, and PNG](Experiment01_Paper_Figures_SVG_PDF_PNG.zip)**. This exact 15-file bundle (including original addendum plots and source tables) was committed with Git blob SHA `ac6d7c2bd57f8d35526673fe1846a47af2e22aec`; SHA-256 `3b5b18c3754884bc8114aaa41b6a8ca0ec4bbb3624c61bf74220b3fce575acb8`.


These are **publication-draft vector graphics** based on the archived full 36-layer geometry and the random-direction addendum.

- [Refusal: layer-wise old / LODO / pairwise / random](fig_exp01_refusal_lodo_random.svg)
- [Truthfulness: layer-wise old / LODO / pairwise / random](fig_exp01_honesty_lodo_random.svg)
- [Summary: old vs LODO + N](fig_exp01_summary_comparison.svg)

All three SVGs are directly viewable/downloadable from GitHub and scalable for the paper. These are not the original Kaggle PNG bytes.

## Generate 300-dpi PNGs, print PDF, and fresh SVGs

From anywhere with Python, pandas, numpy and matplotlib:

\`\`\`bash
python acl_improvements/experiments/01_LODO_Geometry__CrossDomain/figures/export_paper_figures.py
\`\`\`

This **tested, CPU-only script** reads the exact archived results under \`../data/\`. It writes these 10 files to \`figures/generated/\`:

- \`exp01_refusal_layerwise.{svg,pdf,png}\`
- \`exp01_honesty_layerwise.{svg,pdf,png}\`
- \`exp01_summary_old_lodo_N.{svg,pdf,png}\`
- \`SHA256_MANIFEST.json\` documenting generated artifact checksums.

The SVGs are editable and PDF is vector; PNGs are 300 dpi. Keep all formats with the paper submission, including captions/alt descriptions from the main README.

## Source / provenance

Old vs LODO: [full-precision Experiment 01 summary](../data/geometry_summary.csv).
Random direction baseline: [Kaggle-generated reference values](../data/addendum/random_direction_reference.json).
Samples per domain: [pair counts](../data/pair_counts.csv).

Random-direction percentiles are a simple **reference distribution**, not confidence bounds on the observed model directions. These plots do not establish causality.
