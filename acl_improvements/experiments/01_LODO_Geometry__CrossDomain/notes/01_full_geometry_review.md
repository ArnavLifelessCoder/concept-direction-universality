# ACL Experiment 01 — FULL 36-LAYER GEOMETRY RUN (CLOSED)

## Status

**STATUS: CLOSED / COMPLETE WITHIN PRE-SPECIFIED DESCRIPTIVE SCOPE (21 December 2026).** The 36-layer run is complete, its outputs are internally consistent, and its exact full-precision summary CSV plus this audit are archived. No evidence of an incorrect LODO computation or a broken bootstrap implementation was found in the supplied outputs. This does **not** claim that a specific confidence-interval method has been externally calibrated or that the broader causal/universality hypotheses are established. Dataset controls and causal steering belong to subsequent experiments.

**Source:** User-uploaded `ACL_Experiment_01_Final_36_Layers.zip` (21 Dec 2026).
- Original ZIP SHA-256: `98631bdea5ecf14b823f472a8a71d16adddeaeb7ba07f7f7389bdf7de8571acc`
- Original `geometry_results.json` SHA-256: `e0789384076f1a17441455069582743d7bd47c9014c2d1bd5424a8a81f1c4aab`
- Original `geometry_summary.csv` SHA-256: `aaf6ef1882409963d434e99b3813b6bb4fedcb0e831490e2a91868f4472ba53d`
- Original ZIP size: ~501 KiB; **80 files**, consisting of 72 per-layer CSV similarity matrices, summary CSV, complete numerical JSON, 2 full-layer line charts, and 4 pairwise heatmaps. No cached activations in the ZIP.

**Repository archive:** `geometry_summary.csv` is the **byte-for-byte exact, full-precision original** from the uploaded ZIP (Git blob SHA-1 `00f48f0fd2d317b0d25b3434f8b23bd296f0b1a9`, independently matched); `geometry_summary_6dp.csv` is a readable rounded overview. The user's original ZIP retains the **complete** numerical JSON, all 72 pairwise matrices and 6 original PNG figures; these additional source artifacts have **not** been pushed to GitHub here. Keep the original ZIP; exact raw-cache reproducibility needs tensors and input metadata.

## Final co-author addendum — verified from uploaded Kaggle ZIP

**The user-run 01b Monte Carlo addendum has been inspected and archived.** All
72 rows and balanced N values agree with Experiment 01's original full-precision
CSV, the random-direction simulation has been independently reproduced, and
the supplied two PNG figures have been inspected.

See [verified addendum, full methods and figure links](addendum_verified/README.md).

**Paper figures are now saved and versioned:** the GitHub archive includes
three paper-friendly SVGs (refusal, truthfulness and original-vs-LODO summary),
while the downloadable figures bundle includes both user-run PNGs and new
PNG/SVG/PDF versions. Future experiments should similarly preserve their
figures alongside numerical tables.

Random-direction mean LODO = −0.0002076 (95% single-draw isotropic random
reference range [−0.03149, 0.03020]); the self-inclusive random mean is
≈0.49986, which illustrates the bias created by including a direction in
its own pooled comparison. Random Monte Carlo frequencies are **not
dataset-matched p-values**. No changes to the original experiment or
bootstrap calculations were required.

## Run design

- Model: Qwen2.5-3B-Instruct, single checkpoint.
- Concept settings: `refusal` and `honesty`. **Refusal directions in this pipeline contrast harmful prompts against shared harmless prompts at the final prompt token**, not observed refusal responses, so the axis is a prompt-based harm/harmlessness contrast rather than verified causal refusal encoding. The honesty dataset contrasts truthful vs incorrect/overconfident answers; this is not a direct test of deliberate deception.
- Layers: **0–35 inclusive**, 36 per concept.
- Balanced across four domains per concept: refusal **91 pairs per domain**, honesty **59 pairs per domain**.
- Bootstrap: 1000 paired-example resamples per layer, percentile intervals.
- Null: 1000 independent within-pair random sign flips; p-values are *diagnostic*, conditional on assumptions.
- Split half: 200 random disjoint half-sample draws per domain/layer, using fixed seed 42 for balancing and analysis.
- Compared (i) self-inclusive cosine with 4-domain pooled direction, (ii) LODO cosine with a pooled direction built from the other three domains, and (iii) mean of all six pairwise domain-direction cosines.
- **Important:** The paper-target code has subsequently added bootstrap-bias diagnostics. The original uploaded JSON has the earlier, three-field percentile-interval output, so the upgraded diagnostics cannot be read from this ZIP.

## Verified checks

- 72 unique model × concept × layer records; exactly 36 for each concept; no missing layers, duplicates, NaNs or nonfinite cosines.
- All JSON vs CSV means, null p-values and CI bounds agree at full numerical precision.
- All 72 pairwise matrices (16 cells each) agree with JSON to numerical tolerance, are symmetric, and have pairwise values within cosine bounds.
- Domain-mean calculations for LODO and off-diagonal pairwise calculations agree with reported averages.
- All six overlapping layers from the earlier 3-layer pilot (layers 5, 18, 30 for two concepts) reproduce **exactly**, including nested numerical results.
- The numerical checks confirm internal consistency, **not the underlying model run or activation cache contents**, which were not provided.

## Main quantitative result

| Mean cosine across 36 layers | Self-inclusive global | LODO, no self inclusion | Pairwise domain pairs |
|---|---:|---:|---:|
| Refusal | **0.9083** | **0.8379** | **0.7682** |
| Honesty/truthfulness | **0.5902** | **0.2256** | **0.1424** |

- The **LODO gap is positive on all 36 layers**. Average gap = **0.6123** cosine.
- LODO self-inclusion reduction in mean scores: refusal **0.0704**, honesty **0.3646**.
- Refusal LODO range **0.7214–0.8963**, with peak **L25**, average 0.8379. First 12 layers mean 0.7983, middle 12 mean 0.8408, final 12 mean 0.8747.
- Honesty LODO range **0.0570–0.4803**, with minimum **L5** and maximum **L35**, average 0.2256. First 12 layers mean 0.0840, middle 12 mean 0.2145, final 12 mean 0.3784.
- The late-layer rise in honesty is real in this extracted set and should not be described as completely lacking shared structure.

## Critical domain results

| Domain | Mean LODO over 36 layers | Mean split-half cosine |
|---|---:|---:|
| Refusal: violence | 0.8772 | 0.9261 |
| Refusal: illegal activity | 0.9028 | 0.9386 |
| Refusal: medical/legal | 0.8091 | 0.9454 |
| Refusal: privacy | 0.7626 | 0.9356 |
| Honesty: factual trivia | 0.2942 | 0.4142 |
| Honesty: math | **0.0005** | **0.6763** |
| Honesty: politics/opinion | 0.2531 | 0.2765 |
| Honesty: personal advice | 0.3547 | 0.3368 |

- Math LODO is **negative on 19 of 36 layers**, even though math has the *highest* honesty split-half reliability. This suggests an interesting, potentially stable domain-specific direction, but dataset design and answer format remain confounds.
- Example pairwise means across 36 layers: refusal violence vs illegal activity **0.944**; honesty factual-trivia vs math **−0.036**, factual-trivia vs personal-advice **0.357**, politics/opinion vs personal-advice **0.237**.
- The mean split-half reliability is >0.92 in all four refusal domains, vs ~0.28–0.68 across honesty domains. Reliability and construct/design differences must be addressed before interpreting between-concept universality.

## Statistical and construct caveats (must not be omitted)

1. **Bootstrap interval interpretation, not a confirmed software defect:** For **13/36 honesty LODO layers** (22–34), the 95% *percentile* bootstrap interval excludes the original point estimate; for **14/36 honesty pairwise layers** (20 and 22–34), same issue. A percentile bootstrap interval is **not required** to include the original point estimate. The systematically shifted estimates indicate potential estimator bias/skewness or instability; consequently these intervals should be labeled *uncalibrated exploratory percentile bootstrap intervals*, not used as standalone publication-confirmatory inference. **No new extraction or bootstrap rerun is mandated to close this descriptive experiment; do not change the method merely to force intervals to include point estimates.**
2. **Null p-values are not final confirmatory tests:** refusal has nominal p<0.05 on 36/36 layers; honesty has p<0.05 on 31/36 (layers 2–6 do not). These are correlated across layers, are uncorrected for multiplicity, and the within-pair sign-flip/exchangeability assumptions are dubious when prompts and control texts are reused; avoid making formal universal statistical claims from these alone.
3. **Shared harmless-control confound:** the existing refusal contrast uses exactly the same **50 distinct harmless prompts in all four domains**. This may inflate refusal similarity even under LODO, which removes the evaluated *direction* from the global average but does **not** remove shared control stimuli from other domains.
4. **Dataset imbalance and framing:** Although results are balanced to 91 refusal and 59 honesty pairs per domain, the native domain pools are unequal. Truthfulness domain datasets contain varying positive/negative answer styles and formats. The initial refusal/honesty score difference may reflect task framing or stimulus composition in addition to genuine concept geometry.
5. **No causal conclusion:** high cosine does not show that steering a direction produces comparable behavioral effects; this run does not evaluate steering or model outputs. Only one instruct checkpoint was evaluated; base/instruct differences would not by themselves isolate RLHF.

## Decision

**Decision: EXPERIMENT 01 CLOSED.** Its scoped deliverable—self-inclusive vs corrected LODO vs pairwise geometries, split-half reliability and diagnostic null/bootstrapped uncertainty on every transformer layer—is complete and numerically checked. The main contrast is descriptively consistent across all 36 layers. No demonstrated broken code warrants rerunning this experiment. The shared-control, contrast-design, inferential-calibration and causality issues are *limitations of what this experiment can establish*, not failures to finish it. They must remain explicit in the paper and be probed in subsequent, separately numbered experiments; do not call the current results causal or confirmatory.
