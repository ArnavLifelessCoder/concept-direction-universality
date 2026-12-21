# Data files — Experiment 01

| File | Contents |
|---|---|
| [geometry_summary.csv](geometry_summary.csv) | **Exact original** full-precision table: 36 layers × 2 concepts = 72 rows, with LODO, original and pairwise means, bootstrap intervals and diagnostic null probabilities |
| [pair_counts.csv](pair_counts.csv) | Four domains per concept; 91 balanced contrast pairs/domain for refusal, 59/domain for truthfulness |
| [addendum/old_vs_lodo_with_N.csv](addendum/old_vs_lodo_with_N.csv) | Verified original Kaggle addendum side-by-side concept summary and N |
| [addendum/layerwise_vs_random_lodo.csv](addendum/layerwise_vs_random_lodo.csv) | All 72 comparisons and descriptive independent-random LODO reference |
| [addendum/random_direction_reference.json](addendum/random_direction_reference.json) | 10,000-draw isotropic Monte Carlo parameters and reference percentiles |
| [addendum/METHODS_AND_LIMITATIONS.txt](addendum/METHODS_AND_LIMITATIONS.txt) | Text explanation from the original Kaggle addendum |

## Complete original source archives (committed and hash-verified)

- [**Original Experiment 01 — 80-file Kaggle ZIP**](source_archives/ACL_Experiment_01_Full_36_Layers.zip): all 36 layers, both concepts, 72 pairwise matrices, full `geometry_results.json`, original `geometry_summary.csv`, and 6 original PNG figures. SHA-256: `98631bdea5ecf14b823f472a8a71d16adddeaeb7ba07f7f7389bdf7de8571acc`. Git blob: `4c3615a82d2b5851957e36f18cf097803420c716`.
- [**Original random-baseline Kaggle addendum ZIP**](source_archives/ACL_Experiment_01_Random_Baseline_Addendum.zip): 2 original PNG graphs, 2 CSV tables, baseline JSON and methods note. SHA-256: `188c270dac8b4d16d61c8c573c7302984ccf01f16df452192c1eefaea7a5612e`. Git blob: `5845cd73111c509d3d27fe373a107c89c1fa4921`.
- [**Compact 74-file numerical archive**](full_geometry_results_and_72_matrices.tar.xz): exact original `geometry_results.json`, all 72 matrix CSVs, and the summary CSV, without PNGs. SHA-256: `a3eae686d63e13fa4009ecef6c9828c9547aff8a8bacab8d0dc54c5624165ed1`. Extract using `tar -xJf full_geometry_results_and_72_matrices.tar.xz` in an empty folder.

**Don't confuse contrast pairs with independent controls.** The refusal dataset repeats 50 harmless controls across all four domains. For truly independent analyses, access the original activation caches and experimental manifests as well.
