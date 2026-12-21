# Data files — Experiment 01

| File | Contents |
|---|---|
| [geometry_summary.csv](geometry_summary.csv) | **Exact original** full-precision table: 36 layers × 2 concepts = 72 rows, with LODO, original and pairwise means, bootstrap intervals and diagnostic null probabilities |
| [pair_counts.csv](pair_counts.csv) | Four domains per concept; 91 balanced contrast pairs/domain for refusal, 59/domain for truthfulness |
| [addendum/old_vs_lodo_with_N.csv](addendum/old_vs_lodo_with_N.csv) | Verified original Kaggle addendum side-by-side concept summary and N |
| [addendum/layerwise_vs_random_lodo.csv](addendum/layerwise_vs_random_lodo.csv) | All 72 comparisons and descriptive independent-random LODO reference |
| [addendum/random_direction_reference.json](addendum/random_direction_reference.json) | 10,000-draw isotropic Monte Carlo parameters and reference percentiles |
| [addendum/METHODS_AND_LIMITATIONS.txt](addendum/METHODS_AND_LIMITATIONS.txt) | Text explanation from the original Kaggle addendum |

**Original full 36-layer ZIP:** \`ACL_Experiment_01_Final_36_Layers.zip\` (SHA-256 \`98631bdea5ecf14b823f472a8a71d16adddeaeb7ba07f7f7389bdf7de8571acc\`), contains 72 individual pairwise matrix CSVs, full \`geometry_results.json\`, original graphs, and the table. Those files are **not yet all individually committed to GitHub**. Do not mistake this curated repository folder for the complete original raw-output ZIP.

**Original Kaggle addendum ZIP:** \`ACL_Experiment_01_Random_Baseline_Addendum(1).zip\` (SHA-256 \`188c270dac8b4d16d61c8c573c7302984ccf01f16df452192c1eefaea7a5612e\`), contains two PNG graphs, the CSVs, reference JSON and a methods note. Values have been mirrored here as text, and paper-facing SVG figures are stored in \`../figures/\`.

For fully independent verification or new scientific analyses, retain and share the source ZIPs and the activation caches; no paper claim should be based solely on this compressed repository overview.
