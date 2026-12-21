# Experiment 01 — calibrated geometry (preliminary 3-layer run)

**Status: preliminary, not paper-ready.** This directory archives the uploaded numerical results from the completed Kaggle notebook. It must not be confused with a complete 36-layer, controlled-dataset experiment.

- Model: `qwen-2.5-3b-instruct`
- Layers: 5, 18, 30
- Concepts: prompt-based refusal; response-answer-based truthfulness (called `honesty` in the original pipeline)
- Balanced sample counts: refusal **91 pairs/domain**, truthfulness **59 pairs/domain** (each with four domains).
- Parameters: seed=42, pair bootstrap=1000 resamples, within-pair label sign-flip null=1000, split-half resampling=200.
- Source code shown by the user's notebook: `fd4c266ef60256688cc45b67ee020ec952f1621b`.
- Uploaded ZIP name: `ACL_Experiment_01_Results.zip`; 12 files, including four PNG figures.
- Original `geometry_results.json` SHA-256: `fee682db0e3ab93e4acb804c352a9d981e4b47ac444da9fba4aa0933347413f1`.
- Original `geometry_summary.csv` SHA-256: `9e7fb0ac86f3378e44849366446699c7d240cdada31e4a12c42036fbf1774fad`.

## Recover the uploaded full numerical JSON

This archive stores the original JSON **losslessly** as `geometry_results.json.zlib.b64`. Run from this directory:

```python
from pathlib import Path
import base64, zlib
p = Path("geometry_results.json.zlib.b64")
Path("geometry_results.json").write_bytes(zlib.decompress(base64.b64decode(p.read_text())))
```

The reconstructed JSON includes per-domain LODO scores, full pairwise matrices, split-half reliability distributions, percentile bootstrap intervals, label-swap nulls, and sample counts. `geometry_summary.csv` is committed separately for easy inspection.

## Highlights

| Concept | Layer | Self-inclusive | LODO | Pairwise |
|---|---:|---:|---:|---:|
| Refusal | 5 | 0.893 | 0.812 | 0.732 |
| Refusal | 18 | 0.903 | 0.827 | 0.754 |
| Refusal | 30 | 0.926 | 0.871 | 0.811 |
| Truthfulness | 5 | 0.510 | 0.057 | 0.023 |
| Truthfulness | 18 | 0.577 | 0.204 | 0.115 |
| Truthfulness | 30 | 0.657 | 0.362 | 0.245 |

## Reviewer-critical interpretation cautions

1. **Self-inclusion inflation:** the original global vector includes each evaluated domain; report LODO and pairwise scores alongside the original.
2. **Within-domain reliability:** refusal split-half mean cosine ~0.89–0.96, while truthfulness ranges approximately 0.17–0.69, depending on domain and layer. Low cross-domain truthfulness scores may partly reflect weak/unstable estimators; *do not attribute the entire gap to domain fragmentation*.
3. **Null test:** truthfulness L5 LODO mean 0.057, label-swap upper-tail p≈0.093; insufficient evidence of positive alignment under this null. Refusal LODO null p≈0.001 at all three evaluated layers.
4. **Bootstrap bias diagnostic:** at truthfulness L30, reported point LODO=0.3619 but percentile interval=[0.2079, 0.3479], which excludes its point estimate. The self-inclusive and pairwise intervals for that layer also fail to contain their points. Reassess bootstrap bias/calibration and show uncertainty appropriately before publication. Percentile intervals do *not* mathematically have to include the point, but systematic exclusion calls for investigation.
5. **Dataset and construct limitations:** refusal shares a common harmless pool; truthfulness domain contrasts have different answer styles and contain only 59 balanced pairs/domain. Some domain variation may be confounded with control-pool or answer-format variation. The original "honesty" operationalization primarily measures truthful vs false answers, not deceptive intent.
6. **Independence caveat:** within-pair label swapping assumes exchangeability and the current data may share controls. The saved p-values are diagnostics, not definitive claims of universality.
7. **Limited layers/models:** only three selected layers of the Qwen 3B Instruct checkpoint were analyzed. Perform all 36 layers, controlled datasets, and behavioral steering before considering paper-ready.

**Figures:** the four original PNG plots remain in the uploaded ZIP, not here; their plotted numeric values are reproduced by the JSON + CSV. GPU activation tensors were not included in the ZIP, so full end-to-end independent rerun cannot be verified from this archive alone.

**Validation performed:** ZIP file listing, JSON parsing and completeness for 6 runs, CSV/JSON consistency, arithmetic checks of mean LODO values, recorded SHA-256 hashes. Raw activation-level reproducibility and provenance cannot be independently verified without cached tensors/metadata.
