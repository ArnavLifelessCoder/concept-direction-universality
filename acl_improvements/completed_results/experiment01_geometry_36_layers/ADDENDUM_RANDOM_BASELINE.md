# Experiment 01 closeout addendum — independent random-direction LODO (completed)

**Status: COMPLETE, CPU-only; original Experiment 01 output and bootstrap method unchanged.**

- Reproducible notebook: [01b_random_baseline_and_old_vs_lodo.ipynb](../../notebooks/01b_random_baseline_and_old_vs_lodo.ipynb)
- Input: validated 72-row full-precision `geometry_summary.csv`, SHA-256 `aaf6ef1882409963d434e99b3813b6bb4fedcb0e831490e2a91868f4472ba53d`.
- `pair_counts.csv` was derived from the original uploaded full JSON and records 4 domains per concept, 91 paired contrast rows/domain for refusal and 59/domain for honesty.
- Outputs in this folder: `addendum_old_vs_lodo_with_N.csv` and `addendum_random_direction_reference.json`. Notebook also exports a layerwise CSV and figures; user-facing `ACL_Experiment_01_Random_Baseline_Addendum.zip` contains these.

## Methods and results

For the sanity check, sample **10,000 independent sets of 4 isotropic Gaussian random vectors in 2048 dimensions**, normalize each vector to unit length, then compute the identical leave-one-domain-out (LODO) and self-inclusive cosines for the 4 vectors. Seed = 20261221. Use identical random reference distribution for every layer/concept because dimension and number of domains are the same; this is not a matched activation null.

Random **LODO mean** = **−0.00021**. Its **single-draw 2.5%–97.5% reference percentile range** is **[−0.03149, 0.03020]**.

Random **self-inclusive mean** = **0.49986**, demonstrating the ~0.5 self-inclusion effect even with independent directions. Random mean pairwise cosine = −0.00012.

| 36-layer means | N/domain | 4-domain contrast rows | Original self-inclusive | LODO | Direct pairwise |
|---|---:|---:|---:|---:|---:|
| Refusal | 91 | 364 | **0.9083** | **0.8379** | 0.7682 |
| Honesty/truthfulness | 59 | 236 | **0.5902** | **0.2256** | 0.1424 |

All 72 observed corrected LODO scores exceed the 97.5th percentile of the *isotropic random-direction* reference (minimum observed 0.0570). This is **only a simple chance-orientation sanity check**; it does not establish statistically calibrated domain universality or correct for confounds.

**Interpretive caveats:** (i) four refusal domains reuse the same 50 harmless examples, so total contrast rows are not independently sampled stimuli; (ii) random isotropic unit vectors do not match the original activation distribution, vector norms, reuse pattern, domain task framing, or estimator reliability; (iii) per-layer random-reference tail frequencies are descriptive, not experimental p-values (and no multiple-comparison correction is implied); (iv) the previous label-swap null and percentile bootstrap estimates were not modified; (v) no behavior/steering or new model was tested.

**Decision:** Co-author-requested independent random LODO reference plus old/new/N table are now delivered. Experiment 01 remains **CLOSED within its original descriptive geometry scope**. Dataset confounds and behavioral causality are questions for planned follow-ups, not reasons to rewrite or rerun this experiment.
